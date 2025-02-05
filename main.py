import json
import os
import re
import time
import google.generativeai as genai
from pathlib import Path
from diskcache import Cache
import pandas as pd
from datetime import datetime
from tqdm import tqdm

def get_cache():
    """Инициализация кэша."""
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache')
    return Cache(cache_dir)

def get_file_hash(file_path):
    """Получение хэша файла для кэширования."""
    import hashlib
    with open(file_path, 'rb') as f:
        file_hash = hashlib.md5(f.read()).hexdigest()
    return f"{os.path.basename(file_path)}_{file_hash}"

def find_pdf_files(directory):
    """Рекурсивно ищет все PDF файлы в указанной директории."""
    pdf_files = []
    print("Поиск PDF файлов...")
    for path in tqdm(list(Path(directory).rglob('*.pdf')), desc="Сканирование директорий"):
        pdf_files.append(str(path))
    return pdf_files

def upload_to_gemini(path, mime_type=None):
    """Uploads the given file to Gemini."""
    file = genai.upload_file(path, mime_type=mime_type)
    print(f"Uploaded file '{file.display_name}' as: {file.uri}")
    return file

def wait_for_files_active(files):
    """Waits for the given files to be active."""
    print("Waiting for file processing...")
    pbar = tqdm(total=100, desc="Обработка файла")
    for name in (file.name for file in files):
        file = genai.get_file(name)
        progress = 0
        while file.state.name == "PROCESSING":
            if progress < 90:  # Искусственное ограничение для прогресс-бара
                progress += 10
                pbar.update(10)
            time.sleep(10)
            file = genai.get_file(name)
        pbar.update(100 - progress)  # Завершаем прогресс-бар
    pbar.close()
    print("File ready")

def process_pdf(pdf_path, model, prompt, cache, pbar=None):
    """Обрабатывает один PDF файл и возвращает результат в формате JSON."""
    try:
        # Проверяем кэш
        file_hash = get_file_hash(pdf_path)
        cached_result = cache.get(file_hash)
        if cached_result is not None:
            if pbar:
                pbar.set_description(f"Используется кэш: {os.path.basename(pdf_path)}")
            return cached_result

        if pbar:
            pbar.set_description(f"Обработка: {os.path.basename(pdf_path)}")

        # Если в кэше нет, обрабатываем файл
        file = upload_to_gemini(pdf_path, mime_type="application/pdf")
        wait_for_files_active([file])
        
        chat_session = model.start_chat(
            history=[
                {
                    "role": "user",
                    "parts": [file],
                }
            ]
        )
        
        response = chat_session.send_message(prompt)
        cleaned_text = re.sub(r"`json\n*|`", "", response.text)
        
        result = json.loads(cleaned_text)
        
        # Добавляем метаданные
        result["file_path"] = pdf_path
        result["file_name"] = os.path.basename(pdf_path)
        result["processed_at"] = datetime.now().isoformat()
        
        # Сохраняем в кэш
        cache.set(file_hash, result)
        
        return result
    
    except Exception as e:
        error_result = {
            "file_path": pdf_path,
            "file_name": os.path.basename(pdf_path),
            "error": str(e),
            "processed_at": datetime.now().isoformat()
        }
        # Сохраняем ошибку в кэш тоже
        cache.set(file_hash, error_result)
        print(f"Error processing file {pdf_path}: {str(e)}")
        return error_result

def extract_products_to_excel(results, output_path):
    """Экспорт списка продуктов в Excel."""
    print("Подготовка данных для Excel...")
    products_data = []
    
    for receipt in tqdm(results, desc="Обработка результатов"):
        if "error" in receipt:
            continue
            
        # Изменено с products на itemList
        if "itemList" in receipt:
            for item in receipt["itemList"]:
                product_data = {
                    "Файл чека": receipt["file_name"],
                    "Дата обработки": receipt["processed_at"],
                    "Магазин": receipt.get("storeName", ""),
                    "Сумма чека": receipt.get("paymentAmount", ""),
                    "Валюта": receipt.get("currency", ""),
                    "Наименование": item.get("name", ""),
                    "Категория": item.get("category", ""),
                    "Количество": item.get("quantity", ""),
                    "Сумма": item.get("sum", ""),
                }
                products_data.append(product_data)
    
    if products_data:
        df = pd.DataFrame(products_data)
        
        print("Создание Excel файла...")
        with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
            df.to_excel(writer, sheet_name='Products', index=False)
            
            workbook = writer.book
            worksheet = writer.sheets['Products']
            
            # Автоматическая ширина колонок
            for i, col in tqdm(list(enumerate(df.columns)), desc="Настройка форматирования"):
                column_len = max(df[col].astype(str).apply(len).max(), len(col)) + 2
                worksheet.set_column(i, i, column_len)
        
        print(f"Excel файл создан: {output_path}")
    else:
        print("Нет данных для экспорта в Excel")

def main():
    # Проверяем наличие необходимых переменных окружения
    required_env_vars = ["GEMINI_API_KEY", "PDF_DIRECTORY"]
    missing_vars = [var for var in required_env_vars if var not in os.environ]
    if missing_vars:
        raise EnvironmentError(f"Missing required environment variables: {', '.join(missing_vars)}")
    
    # Инициализируем кэш
    print("Инициализация кэша...")
    cache = get_cache()
    
    # Настраиваем API ключ
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    
    # Получаем путь к директории из переменной окружения
    pdf_directory = os.environ["PDF_DIRECTORY"]
    if not os.path.isdir(pdf_directory):
        raise NotADirectoryError(f"Directory not found: {pdf_directory}")
    
    # Конфигурация модели
    generation_config = {
        "temperature": 0,
        "top_p": 0.1,
        "top_k": 10,
        "max_output_tokens": 8192,
        "response_mime_type": "text/plain",
    }
    
    print("Инициализация модели...")
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash-exp",
        generation_config=generation_config,
    )
    
    # Читаем промпт
    with open('prompt.txt', 'r') as file:
        prompt = file.read()
    
    # Находим все PDF файлы
    pdf_files = find_pdf_files(pdf_directory)
    print(f"Найдено PDF файлов: {len(pdf_files)}")
    
    # Обрабатываем каждый файл
    results = []
    with tqdm(total=len(pdf_files), desc="Общий прогресс") as pbar:
        for pdf_file in pdf_files:
            result = process_pdf(pdf_file, model, prompt, cache, pbar)
            results.append(result)
            pbar.update(1)
    
    # Сохраняем результаты в JSON
    print("\nСохранение результатов...")
    output_json_path = os.path.join(pdf_directory, 'results.json')
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Результаты сохранены в: {output_json_path}")
    
    # Экспортируем продукты в Excel
    output_excel_path = os.path.join(pdf_directory, 'products.xlsx')
    extract_products_to_excel(results, output_excel_path)

if __name__ == "__main__":
    main()