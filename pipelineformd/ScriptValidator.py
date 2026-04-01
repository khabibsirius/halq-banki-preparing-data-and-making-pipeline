from dotenv import load_dotenv
import os
from openai import OpenAI
import re

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_FOLDER = "raw_files"
STAGE1_FOLDER = "cleaned_stage_1"
FINAL_FOLDER = "final_output"

CHUNK_SIZE = 6000



def clean_uzbek_ocr(text):


    text = re.sub(r"[oO]['`‘’]", lambda m: m.group(0)[0] + "‘", text)
    text = re.sub(r"[gG]['`‘’]", lambda m: m.group(0)[0] + "‘", text)


    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)


    text = re.sub(r"<sup>\d+</sup>", "", text)


    text = re.sub(
        r"\b\d+(?:[–-]\d+)?-(бетлар|бет|betlar|bet)\b",
        "",
        text,
        flags=re.IGNORECASE
    )


    text = re.sub(r"\(\d{1,4}\)", "", text)


    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)


    text = re.sub(r"!\[\]\(_page_\d+_.*?\.(?:jpeg|png|jpg)\)", "", text)


    noise_patterns = [
        r"ISBN\s+[0-9\-xX]+",
        r"UO['‘]?[KК]:?\s+\d+.*",
        r"KBK\s+\d+.*",
        r"TOSHKENT\s*-\s*20\d{2}",
    ]

    for pattern in noise_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)


    text = re.sub(
        r"([a-zа-яёқўғҳ])\n([a-zа-яёқўғҳ])",
        r"\1 \2",
        text,
        flags=re.IGNORECASE
    )


    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()



def deep_script_repair(text, script_type="latin"):
    if script_type == "cyrillic":
        replacements = {
            "УЎУ": "УЎК",
        }
    else:
        replacements = {
            "o'": "o‘",
            "g'": "g‘",
            "’": "‘",
        }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"([a-zа-я])\n([a-zа-я])", r"\1 \2", text)

    return text




def gpt_markdown_repair(text_chunk):
    prompt = f"""
You are an expert document formatter.

The following text is a raw OCR export of an Uzbek textbook.

Tasks:
- Fix broken tables
- Remove page headers/footers
- Fix formatting issues
- Structure content cleanly in Markdown
- Do NOT summarize
- Do NOT remove content

TEXT:
{text_chunk}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a precise OCR repair assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1,
    )

    return response.choices[0].message.content



def chunk_text(text, size=CHUNK_SIZE):
    for i in range(0, len(text), size):
        yield text[i:i + size]




def process_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Stage 1
    content = clean_uzbek_ocr(content)

    # Stage 2
    content = deep_script_repair(content)

    # Stage 3
    final_text = ""
    for chunk in chunk_text(content):
        repaired = gpt_markdown_repair(chunk)
        final_text += repaired + "\n\n"

    return final_text.strip()


def main():
    os.makedirs(FINAL_FOLDER, exist_ok=True)

    for filename in os.listdir(INPUT_FOLDER):
        if filename.endswith(".md"):
            path = os.path.join(INPUT_FOLDER, filename)
            result = process_file(path)

            output_path = os.path.join(FINAL_FOLDER, filename)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result)

            print(f"Processed: {filename}")


if __name__ == "__main__":
    main()