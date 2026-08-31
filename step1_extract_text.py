# -*- coding: utf-8 -*-
"""
1단계: 원천 데이터 로딩 및 텍스트 추출
지원 형식: pdf, docx, xlsx, hwp(hwp5 필요), 이미지(ocr)
"""
import os
import sqlite3

DB_PATH = "db/pipeline.db"


def extract_pdf(path):
    import pdfplumber
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text.append(t)
    return "\n".join(text)


def extract_docx(path):
    import docx
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def extract_xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    text = []
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            line = " ".join(str(c) for c in row if c is not None)
            if line.strip():
                text.append(line)
    return "\n".join(text)


def extract_hwp(path):
    # pyhwp 설치 필요: pip install pyhwp
    import subprocess
    try:
        result = subprocess.run(
            ["hwp5txt", path], capture_output=True, text=True, check=True
        )
        return result.stdout
    except Exception as e:
        return f"[HWP 추출 실패: {e}]"


def extract_image_ocr(path):
    import pytesseract
    from PIL import Image
    img = Image.open(path)
    return pytesseract.image_to_string(img, lang="kor+eng")


def extract_txt(path):
    """텍스트 파일 (인코딩 자동 감지: utf-8 우선, 실패시 cp949)"""
    encodings = ["utf-8", "cp949", "euc-kr"]
    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
    # 전부 실패하면 오류 무시하고 강제로 읽기
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_zip(path, extract_root="data/_unzipped"):
    """
    zip 압축 해제 후 내부 파일들을 재귀적으로 각각 텍스트 추출
    반환값: [(내부파일명, 텍스트, 파일유형), ...] 리스트
    """
    import zipfile

    results = []
    base_name = os.path.splitext(os.path.basename(path))[0]
    target_dir = os.path.join(extract_root, base_name)
    os.makedirs(target_dir, exist_ok=True)

    with zipfile.ZipFile(path, "r") as zf:
        # 한글 파일명 깨짐 방지 (cp437 -> cp949 재인코딩 시도)
        for member in zf.namelist():
            try:
                decoded_name = member.encode("cp437").decode("cp949")
            except Exception:
                decoded_name = member
            zf.extract(member, target_dir)
            extracted_path = os.path.join(target_dir, member)
            renamed_path = os.path.join(target_dir, decoded_name)
            if extracted_path != renamed_path and os.path.exists(extracted_path):
                os.makedirs(os.path.dirname(renamed_path) or target_dir, exist_ok=True)
                try:
                    os.rename(extracted_path, renamed_path)
                except Exception:
                    renamed_path = extracted_path

            if os.path.isdir(renamed_path):
                continue
            inner_ext = os.path.splitext(renamed_path)[1].lower()
            if inner_ext not in (".pdf", ".docx", ".xlsx", ".xlsm", ".hwp", ".hwpx",
                                  ".png", ".jpg", ".jpeg", ".txt"):
                continue
            try:
                inner_text, inner_type = extract_text(renamed_path)
                results.append((os.path.basename(renamed_path), inner_text, inner_type))
            except Exception as e:
                print(f"[zip 내부파일 추출실패] {renamed_path}: {e}")

    return results


def extract_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_pdf(path), "pdf"
    elif ext == ".docx":
        return extract_docx(path), "docx"
    elif ext in (".xlsx", ".xlsm"):
        return extract_xlsx(path), "xlsx"
    elif ext in (".hwp", ".hwpx"):
        return extract_hwp(path), "hwp"
    elif ext in (".png", ".jpg", ".jpeg"):
        return extract_image_ocr(path), "image"
    elif ext == ".txt":
        return extract_txt(path), "txt"
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {ext}")


def save_document(file_path):
    """
    zip 파일이면 내부 파일들을 각각 별도 문서로 저장,
    그 외 형식은 단일 문서로 저장
    """
    ext = os.path.splitext(file_path)[1].lower()
    doc_ids = []

    if ext == ".zip":
        inner_results = extract_zip(file_path)
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        for inner_name, inner_text, inner_type in inner_results:
            cur.execute(
                """INSERT INTO documents (file_name, file_type, raw_text, source_path)
                   VALUES (?, ?, ?, ?)""",
                (inner_name, inner_type, inner_text,
                 f"{file_path}::{inner_name}"),
            )
            doc_id = cur.lastrowid
            doc_ids.append(doc_id)
            print(f"[zip 내부저장완료] doc_id={doc_id}, file={inner_name} (원본zip={file_path})")
        conn.commit()
        conn.close()
        return doc_ids

    text, file_type = extract_text(file_path)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO documents (file_name, file_type, raw_text, source_path)
           VALUES (?, ?, ?, ?)""",
        (os.path.basename(file_path), file_type, text, file_path),
    )
    conn.commit()
    doc_id = cur.lastrowid
    conn.close()
    print(f"[저장완료] doc_id={doc_id}, file={file_path}, 길이={len(text)}자")
    return doc_id


if __name__ == "__main__":
    # 예시: data 폴더 내 모든 파일 처리
    data_dir = "data"
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        try:
            save_document(fpath)
        except Exception as e:
            print(f"[에러] {fname}: {e}")