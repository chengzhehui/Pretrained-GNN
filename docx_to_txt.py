import os

from docx import Document


def docx_to_txt(docx_path: str, txt_path: str | None = None, encoding: str = "utf-8") -> str:
    """
    将 .docx 文件中的纯文本内容导出为 .txt 文件。

    :param docx_path: 输入的 .docx 文件路径
    :param txt_path: 输出的 .txt 文件路径（可选，不填则与 docx 同名，仅后缀改为 .txt）
    :param encoding: 写入 txt 时使用的编码，默认 utf-8
    :return: 实际写入的 txt 文件路径
    """
    if not os.path.isfile(docx_path):
        raise FileNotFoundError(f"未找到文件: {docx_path}")

    if txt_path is None:
        base, _ = os.path.splitext(docx_path)
        txt_path = base + ".txt"

    # 读取 docx 文档
    document = Document(docx_path)

    # 将段落按行写出；如果有需要，也可以在此处过滤空行
    lines: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            lines.append(text)

    # 将文本写入 txt 文件
    with open(txt_path, "w", encoding=encoding, newline="\n") as f:
        f.write("\n".join(lines))

    return txt_path


def main():
    # 默认读取当前项目根目录下的目标文件名
    docx_name = "融合BIM语义、空间、拓扑多维表征的预训练图神经网络.docx"
    docx_path = os.path.join(os.path.dirname(__file__), docx_name)

    try:
        txt_path = docx_to_txt(docx_path)
        print(f"转换完成，输出文件: {txt_path}")
    except Exception as e:
        print(f"转换失败: {e}")


if __name__ == "__main__":
    main()


