"""去掉所有chapter文件中 \\begin{equation} 前的空行"""
import re
import glob
import os

base = os.path.dirname(os.path.abspath(__file__))
section_dir = os.path.join(base, "sections")
print(f"扫描目录: {section_dir}")

files = sorted(glob.glob(os.path.join(section_dir, "chapter*.tex")))
print(f"找到 {len(files)} 个文件: {[os.path.basename(f) for f in files]}")

for f in files:
    with open(f, "r", encoding="utf-8") as fh:
        text = fh.read()

    before_count = len(re.findall(r'\r?\n\r?\n\\begin\{equation', text))

    # 处理 \r\n 和 \n 两种换行
    new_text = re.sub(r'(\r?\n)\r?\n(\\begin\{equation)', r'\1\2', text)

    after_count = len(re.findall(r'\r?\n\r?\n\\begin\{equation', new_text))
    fixed = before_count - after_count

    if new_text != text:
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(new_text)
        print(f"  {os.path.basename(f)}: 修复了 {fixed} 处公式前空行")
    else:
        print(f"  {os.path.basename(f)}: 无需修改 (找到 {before_count} 处匹配)")

print("完成")
