import json
import os
import re
import time
import google.generativeai as genai
from pathlib import Path

def find_pdf_files(directory):
    """Рекурсивно ищет все PDF файлы в указанной директории."""
    pdf_files = []
    for path in Path(directory).rglob('*.pdf'):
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
    for name in (file.name for file in files):
        file = genai.get_file(name)
        while file.state.name == "PROCESSING":
            print(".", end="", flush=True)
            time.sleep(10)
            file = genai.get_file(name)
        if file.state.name != "ACTIVE":
            raise Exception(f"File {file.name} failed to process")
    print("...all files ready")
    print()

def process_pdf(pdf_path, model, prompt):
    """Обрабатывает один PDF файл и возвращает результат в формате JSON."""
    try:
        # Загружаем файл
        file = upload_to_gemini(pdf_path, mime_type="application/pdf")
        wait_for_files_active([file])
        
        # Создаем новую чат-сессию для каждого файла
        chat_session = model.start_chat(
            history=[
                {
                    "role": "user",
                    "parts": [file],
                }
            ]
        )
        
        # Отправляем промпт и получаем ответ
        response = chat_session.send_message(prompt)
        cleaned_text = re.sub(r"`json\n*|`", "", response.text)
        
        # Парсим JSON из ответа
        result = json.loads(cleaned_text)
        
        # Добавляем информацию о файле в результат
        result["file_path"] = pdf_path
        result["file_name"] = os.path.basename(pdf_path)
        
        return result
    
    except Exception as e:
        print(f"Error processing file {pdf_path}: {str(e)}")
        return {
            "file_path": pdf_path,
            "file_name": os.path.basename(pdf_path),
            "error": str(e)
        }

def main():
    # Проверяем наличие необходимых переменных окружения
    required_env_vars = ["GEMINI_API_KEY", "PDF_DIRECTORY"]
    missing_vars = [var for var in required_env_vars if var not in os.environ]
    if missing_vars:
        raise EnvironmentError(f"Missing required environment variables: {', '.join(missing_vars)}")
    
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
    
    # Создаем модель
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
    for pdf_file in pdf_files:
        print(f"\nОбработка файла: {pdf_file}")
        result = process_pdf(pdf_file, model, prompt)
        results.append(result)
    
    # Сохраняем результаты в JSON файл
    output_path = os.path.join(pdf_directory, 'results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nРезультаты сохранены в: {output_path}")



if __name__ == "__main__":
    main()