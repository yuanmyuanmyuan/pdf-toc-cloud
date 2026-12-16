from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time


PAGE_BLOCK_START = "<TOC_PAGE>"
PAGE_BLOCK_END = "</TOC_PAGE>"
FINAL_BLOCK_START = "<TOC_CONTENT_START>"
FINAL_BLOCK_END = "<TOC_CONTENT_END>"

GROUP_TOC_PROMPT = f"""按图片顺序提取这些连续目录页，每行格式为“标题 .... 页码”。
你的输出将由程序直接与前后连续页组的结果拼接成完整目录。
必须保持原始条目顺序，统一使用每级 2 个空格的层级缩进；去掉页眉、页脚和噪声。
必须识别并保留页面中的“第一章／第1章／第一篇／Chapter 1／Part I”等正式章节或分篇条目。
不要添加图片序号、物理页码、分组标题、说明或 Markdown；不得补充、解释或改写；看不清处用 ?。
同一组内跨图片断开的条目应合并，重复条目只保留一次。
仅输出目录条目，并包裹在：
{PAGE_BLOCK_START}
...
{PAGE_BLOCK_END}
""".strip()


def extract_page_block(raw: str) -> str:
    text = raw or ""
    start = text.find(PAGE_BLOCK_START)
    end = text.find(PAGE_BLOCK_END)
    if start >= 0 and end > start:
        return text[start + len(PAGE_BLOCK_START):end].strip()
    return text.strip()


def build_review_prompt(ordered_groups: list[tuple[int, int, str]]) -> str:
    sections = []
    for first_page, last_page, text in ordered_groups:
        sections.append(f"--- 物理页 {first_page}-{last_page} ---\n{text}")
    joined = "\n\n".join(sections)
    return f"""以下是按 PDF 物理页顺序拼接好的完整目录候选。
请判断它是否已经符合可直接写入 PDF 书签的预期目录样式，以及内容是否存在明显不合理之处。

检查项目：条目格式、层级缩进、章节顺序、页码合理性、重复条目、页眉页脚噪声、跨页或跨组断裂。
目录开头必须是可信的首个正式目录条目，例如“前言／序／绪论／第一篇／第一章／第1章／Chapter 1／Part I”等，
不能以书名、作者、版权信息、页眉页脚、物理页标记、孤立数字、解释性文字或其他奇怪内容开头。
如果正式首条目录之前存在这些噪声，必须判定为 FIXED 并删除；不得删除原书真实存在的前言、序言或绪论条目。
不得依据常识补充原文中不存在的标题或页码，也不得翻译和改写标题。

如果目录无需修改，只返回：
<TOC_STATUS>OK</TOC_STATUS>
<TOC_SUMMARY>用一两句话概括本书目录涉及的主要内容</TOC_SUMMARY>

如果存在问题，请整理后返回：
<TOC_STATUS>FIXED</TOC_STATUS>
<TOC_SUMMARY>用一两句话概括本书目录涉及的主要内容</TOC_SUMMARY>
{FINAL_BLOCK_START}
修正后的完整目录，每行“标题 .... 页码”，每级用 2 个空格缩进
{FINAL_BLOCK_END}

除上述标签外不要输出解释。目录候选如下：
{joined}
""".strip()


def extract_tag(raw: str, tag: str) -> str:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", raw or "", flags=re.S | re.I)
    return match.group(1).strip() if match else ""


def extract_fallback_content(raw: str) -> tuple[str, bool]:
    """Read the fallback TOC and tolerate the observed duplicated closing tag."""
    content = extract_tag(raw, "TOC_CONTENT")
    if content:
        return content, False

    # Some model replies accidentally use </TOC_CONTENT> both to end the
    # summary and to start the directory. Recover only when a second, explicit
    # closing tag exists, so a truncated response is never accepted.
    malformed = re.search(
        r"</TOC_CONTENT>\s*(.*?)\s*</TOC_CONTENT>",
        raw or "",
        flags=re.S | re.I,
    )
    if malformed and malformed.group(1).strip():
        return malformed.group(1).strip(), True
    return "", False


def recognize_front_matter_toc(
    image_paths: list[Path],
    work_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
) -> tuple[str, list[int]]:
    """Inspect every pre-body page in one request and return the cleaned TOC."""
    if not image_paths:
        raise RuntimeError("正文首页之前没有页面，无法进行目录兜底识别")
    mapping = "\n".join(
        f"第 {index} 张图片 = PDF物理第 {index} 页"
        for index in range(1, len(image_paths) + 1)
    )
    prompt = """这些图片按物理页顺序包含同一本PDF从第1页到正文首页前一页的全部页面。
本地初筛未能确定目录范围。请直接观察全部图片，辨别印刷目录条目页，提取并整理完整目录。
要求：
1) 根据标题、条目排列、层级和条目对应的印刷页码综合判断。不要要求必须有“目录”标题、第一章或至少6个数字；首条可以是前言、绪论、篇、主题名称等真实目录条目。
2) 排除封面、版权、编委会、广告、空白页、普通序言/前言正文及章节正文。只有标题的目录扉页不提供条目。目录页可以不连续，不要把两张目录页之间的其他页面内容拼入目录。
3) 按原书顺序合并全部目录条目，合并跨页断行和重复条目，去掉页眉页脚、书名、作者及孤立数字。保留真实前言、序言和附录等目录条目，不得凭正文标题编造目录。
4) 每行“标题 .... 印刷页码”，每级用2个空格缩进。保留原语言、标题和章节编号，不翻译、不改写、不凭常识补全；看不清的页码用 ?。
5) TOC_PAGES是实际包含所提取目录条目的PDF物理页码JSON数组，按升序列出，必须来自下方图片映射；目录正文末尾的页码是印刷页码，两者不要混淆。
6) 必须返回完整目录，不能用省略号或“其余略”代替内容。标签必须逐字按下面示例成对输出，每个标签单独占一行；禁止把任何结束标签写成另一个标签，也不能重复使用同一个结束标签。不输出代码围栏或其他解释。
找到目录时返回：
<TOC_STATUS>FOUND</TOC_STATUS>
<TOC_PAGES>[实际目录物理页码整数列表]</TOC_PAGES>
<TOC_SUMMARY>一两句话概括目录内容</TOC_SUMMARY>
<TOC_CONTENT>
整理后的完整目录
</TOC_CONTENT>
没有找到可信印刷目录时只返回：
<TOC_STATUS>NOT_FOUND</TOC_STATUS>
<TOC_REASON>简要原因</TOC_REASON>

图片映射：
""" + mapping
    raw = call_llm("正文前全部页面目录兜底识别", prompt, image_paths)
    (work_dir / "toc_fallback_reply.md").write_text(raw + "\n", encoding="utf-8")
    status = extract_tag(raw, "TOC_STATUS").upper()
    if status == "NOT_FOUND":
        raise RuntimeError("目录兜底识别未找到目录：" + (extract_tag(raw, "TOC_REASON") or "模型未说明原因"))
    if status != "FOUND":
        raise RuntimeError("目录兜底识别未按要求返回FOUND或NOT_FOUND")
    try:
        pages = json.loads(extract_tag(raw, "TOC_PAGES"))
    except (ValueError, TypeError) as exc:
        raise RuntimeError("目录兜底识别返回的物理页列表无法解析") from exc
    if (
        not isinstance(pages, list)
        or not pages
        or any(type(page) is not int or not 1 <= page <= len(image_paths) for page in pages)
    ):
        raise RuntimeError("目录兜底识别返回的物理页列表为空或超出正文前范围")
    pages = sorted(set(pages))
    content, recovered_tag_error = extract_fallback_content(raw)
    if not content:
        raise RuntimeError("目录兜底识别缺少完整的TOC_CONTENT目录块")
    summary = extract_tag(raw, "TOC_SUMMARY") or "模型未提供目录内容概括。"
    (work_dir / "toc_review_summary.md").write_text(
        f"# 目录审查结果\n\n- 状态：FOUND（全文前置页兜底）\n"
        f"- 标签格式：{'已恢复模型标签错误' if recovered_tag_error else '标准格式'}\n"
        f"- 内容概括：{summary}\n",
        encoding="utf-8",
    )
    return wrap_final_toc(content), pages


def wrap_final_toc(text: str) -> str:
    return f"{FINAL_BLOCK_START}\n{text.strip()}\n{FINAL_BLOCK_END}"


def extract_final_toc(raw: str) -> str:
    match = re.search(
        re.escape(FINAL_BLOCK_START) + r"\s*(.*?)\s*" + re.escape(FINAL_BLOCK_END),
        raw or "",
        flags=re.S,
    )
    return match.group(1).strip() if match else ""


def recognize_two_stage(
    toc_images: list[Path],
    work_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    call_content_llm: Callable[[str, str, list[Path]], str],
    *,
    max_workers: int = 3,
    max_attempts: int = 3,
) -> str:
    result_dir = work_dir / "toc_page_results"
    result_dir.mkdir(parents=True, exist_ok=True)

    ordered_images = sorted(toc_images, key=lambda path: int(path.stem.rsplit("_", 1)[-1]))
    if not ordered_images:
        raise RuntimeError("没有可识别的目录图片")
    group_count = min(max(1, max_workers), len(ordered_images))
    base_size, extra = divmod(len(ordered_images), group_count)
    image_groups: list[list[Path]] = []
    cursor = 0
    for group_index in range(group_count):
        size = base_size + (1 if group_index < extra else 0)
        image_groups.append(ordered_images[cursor:cursor + size])
        cursor += size

    def recognize_group(image_group: list[Path]) -> tuple[int, int, str]:
        first_page = int(image_group[0].stem.rsplit("_", 1)[-1])
        last_page = int(image_group[-1].stem.rsplit("_", 1)[-1])
        last_error: Exception | None = None
        raw = ""
        for attempt in range(1, max(1, max_attempts) + 1):
            try:
                raw = call_llm(
                    f"目录连续页识别-物理页{first_page}-{last_page}-尝试{attempt}",
                    GROUP_TOC_PROMPT,
                    image_group,
                )
                break
            except Exception as exc:
                last_error = exc
                if attempt < max(1, max_attempts):
                    time.sleep(min(2 ** (attempt - 1), 4))
        else:
            raise RuntimeError(
                f"物理页 {first_page}-{last_page} 连续识别失败 {max_attempts} 次"
            ) from last_error
        cleaned = extract_page_block(raw)
        if not cleaned:
            raise RuntimeError(f"物理页 {first_page}-{last_page} 的目录识别结果为空")
        result_path = result_dir / f"physical_{first_page:04d}-{last_page:04d}.md"
        result_path.write_text(cleaned + "\n", encoding="utf-8")
        return first_page, last_page, cleaned

    ordered_results: list[tuple[int, int, str]] = []
    with ThreadPoolExecutor(max_workers=group_count, thread_name_prefix="toc-group") as pool:
        futures = {pool.submit(recognize_group, image_group): image_group for image_group in image_groups}
        for future in as_completed(futures):
            ordered_results.append(future.result())

    ordered_results.sort(key=lambda item: item[0])
    merged = "\n\n".join(
        f"--- 物理页 {first_page}-{last_page} ---\n{text}"
        for first_page, last_page, text in ordered_results
    )
    (work_dir / "toc_pages_merged_raw.md").write_text(merged + "\n", encoding="utf-8")
    joined_toc = "\n".join(text.strip() for _, _, text in ordered_results if text.strip())
    (work_dir / "toc_pages_joined.md").write_text(joined_toc + "\n", encoding="utf-8")

    review_prompt = build_review_prompt(ordered_results)
    review_reply = call_content_llm("目录拼接结果审查", review_prompt, [])
    status = extract_tag(review_reply, "TOC_STATUS").upper()
    summary = extract_tag(review_reply, "TOC_SUMMARY") or "模型未提供目录内容概括。"
    (work_dir / "toc_review_summary.md").write_text(
        f"# 目录审查结果\n\n- 状态：{status or 'UNKNOWN'}\n- 内容概括：{summary}\n",
        encoding="utf-8",
    )

    if status == "OK":
        return wrap_final_toc(joined_toc)
    if status == "FIXED":
        fixed_toc = extract_final_toc(review_reply)
        if not fixed_toc:
            raise RuntimeError("二阶段返回 FIXED，但没有返回修正后的完整目录")
        return wrap_final_toc(fixed_toc)
    raise RuntimeError("二阶段未按要求返回 TOC_STATUS=OK 或 FIXED")
