import pandas as pd
import numpy as np
from mistralai import Mistral
from neo4j import GraphDatabase
from tqdm import tqdm
import time
import os

# Конфигурация
MISTRAL_API_KEY = ""
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "123"

# Проверяем существование файла
CSV_FILE = "movies.csv"

if not os.path.exists(CSV_FILE):
    print(f"❌ Файл '{CSV_FILE}' не найден!")
    print("Убедитесь, что файл находится в той же директории, что и скрипт.")
    print("Или укажите полный путь к файлу.")
    exit(1)

# Инициализация клиентов
mistral_client = Mistral(api_key=MISTRAL_API_KEY)
neo4j_driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD)
)


def load_movies_from_csv(file_path):
    """Загрузить фильмы из CSV файла"""
    print(f"📂 Загрузка данных из {file_path}...")

    try:
        # Читаем CSV файл
        df = pd.read_csv(file_path)

        # Проверяем необходимые колонки
        required_columns = ['id', 'title', 'overview']
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            print(f"⚠️ В файле отсутствуют колонки: {missing_columns}")
            print(f"Доступные колонки: {list(df.columns)}")
            return None

        print(f"✅ Успешно загружено {len(df)} фильмов")
        print(f"📊 Колонки в данных: {list(df.columns)}")
        print(f"📈 Пример данных (первые 3 строки):")
        print(df[['id', 'title', 'overview']].head(3).to_string(index=False))

        # Статистика по описаниям
        overview_stats = df['overview'].apply(lambda x: len(str(x)) if pd.notna(x) else 0)
        print(f"\n📝 Статистика описаний:")
        print(f"  Средняя длина: {overview_stats.mean():.0f} символов")
        print(f"  Минимальная: {overview_stats.min()} символов")
        print(f"  Максимальная: {overview_stats.max()} символов")
        print(f"  Пустых описаний: {df['overview'].isna().sum()}")

        return df

    except Exception as e:
        print(f"❌ Ошибка загрузки CSV файла: {e}")
        return None


def get_embedding(text, model="mistral-embed"):
    """Получить эмбеддинг от Mistral API"""
    if not text or pd.isna(text):
        print(f"⚠️ Пустое описание")
        return None

    text = str(text).strip()
    if len(text) == 0:
        print(f"⚠️ Описание состоит только из пробелов")
        return None

    # Ограничиваем длину
    if len(text) > 8000:
        print(f"⚠️ Описание обрезано с {len(text)} до 8000 символов")
        text = text[:8000]

    try:
        print(f"  📤 Отправка запроса к Mistral API...")
        response = mistral_client.embeddings.create(
            model=model,
            inputs=[text]
        )
        time.sleep(0.1)  # Избегаем rate limit
        embedding = response.data[0].embedding
        print(f"  ✅ Получен эмбеддинг размером {len(embedding)}")
        return embedding
    except Exception as e:
        print(f"❌ Ошибка при получении эмбеддинга: {e}")
        return None


def save_embedding_to_neo4j(movie_id, embedding, title=""):
    """Сохранить эмбеддинг в Neo4j"""
    if embedding is None:
        return False

    query = """
    MATCH (m:Movie {id: $movie_id})
    SET m.embedding = $embedding,
        m.embedding_model = 'mistral-embed',
        m.embedding_generated = true,
        m.embedding_timestamp = datetime()
    RETURN m.title
    """

    try:
        with neo4j_driver.session() as session:
            result = session.run(query,
                                 movie_id=int(movie_id),
                                 embedding=list(embedding))
            saved_title = result.single()[0]
            print(f"  💾 Эмбеддинг сохранен для: {saved_title}")
            return True
    except Exception as e:
        print(f"❌ Ошибка сохранения в Neo4j для фильма '{title}' (ID: {movie_id}): {e}")
        return False


def check_embedding_exists(movie_id):
    """Проверить, существует ли уже эмбеддинг"""
    query = """
    MATCH (m:Movie {id: $movie_id})
    RETURN m.embedding IS NOT NULL as has_embedding
    """

    try:
        with neo4j_driver.session() as session:
            result = session.run(query, movie_id=int(movie_id))
            record = result.single()
            return record["has_embedding"] if record else False
    except Exception as e:
        print(f"⚠️ Ошибка проверки эмбеддинга для ID {movie_id}: {e}")
        return False


def create_movies_in_neo4j(df, batch_size=50):
    """Создать узлы фильмов в Neo4j если их нет"""
    print(f"\n🎬 Создание фильмов в Neo4j...")

    query = """
    MERGE (m:Movie {id: $id})
    SET m.title = $title,
        m.overview = $overview,
        m.genre = $genre,
        m.original_language = $language,
        m.release_date = date($release_date),
        m.vote_average = $vote_avg,
        m.vote_count = $vote_count,
        m.popularity = $popularity,
        m.created_at = datetime()
    """

    created_count = 0
    skipped_count = 0

    with neo4j_driver.session() as session:
        for i in tqdm(range(0, len(df), batch_size), desc="Создание фильмов"):
            batch = df.iloc[i:i + batch_size]

            for _, row in batch.iterrows():
                try:
                    # Проверяем, существует ли уже фильм
                    check_query = "MATCH (m:Movie {id: $id}) RETURN m.id"
                    exists = session.run(check_query, id=int(row["id"])).single()

                    if exists:
                        skipped_count += 1
                        continue

                    # Создаем фильм
                    session.run(
                        query,
                        id=int(row["id"]),
                        title=row["title"],
                        overview=row["overview"] if pd.notna(row["overview"]) else "",
                        genre=row.get("genre", ""),
                        language=row.get("original_language", "en"),
                        release_date=row.get("release_date", "1970-01-01"),
                        vote_avg=float(row.get("vote_average", 0)),
                        vote_count=int(row.get("vote_count", 0)),
                        popularity=float(row.get("popularity", 0))
                    )
                    created_count += 1

                except Exception as e:
                    print(f"⚠️ Ошибка создания фильма {row['id']}: {e}")

    print(f"✅ Создано {created_count} новых фильмов")
    print(f"⏩ Пропущено {skipped_count} (уже существуют)")
    return created_count


def process_embeddings(df, limit=None, start_from=0):
    """Обработать фильмы и сохранить эмбеддинги"""
    if limit:
        df = df.iloc[start_from:start_from + limit]
    else:
        df = df.iloc[start_from:]

    print(f"\n🧠 Генерация эмбеддингов для {len(df)} фильмов...")

    success_count = 0
    failed_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Обработка фильмов"):
        movie_id = row["id"]
        title = row["title"]

        print(f"\n[{success_count + failed_count + 1}/{len(df)}] Фильм: {title}")

        # Проверяем, есть ли уже эмбеддинг
        if check_embedding_exists(movie_id):
            print(f"  ⏩ Эмбеддинг уже существует, пропускаем")
            success_count += 1
            continue

        # Получаем эмбеддинг
        embedding = get_embedding(row["overview"])

        if embedding is not None:
            # Сохраняем в Neo4j
            if save_embedding_to_neo4j(movie_id, embedding, title):
                success_count += 1
            else:
                failed_count += 1
        else:
            failed_count += 1

        # Пауза между запросами
        time.sleep(0.2)

        # Промежуточная статистика
        if (success_count + failed_count) % 5 == 0:
            print(f"\n📊 Промежуточный результат: Успешно: {success_count}, Не удалось: {failed_count}")

    return success_count, failed_count


def main():
    print("=" * 60)
    print("🎬 Система обработки фильмов с Mistral и Neo4j")
    print("=" * 60)

    # 1. Загружаем данные из CSV
    df = load_movies_from_csv(CSV_FILE)
    if df is None:
        print("❌ Не удалось загрузить данные")
        neo4j_driver.close()
        return

    # 2. Создаём фильмы в Neo4j (если их нет)
    created = create_movies_in_neo4j(df)

    if created == 0 and len(df) > 0:
        print("ℹ️ Все фильмы уже существуют в базе")

    # 3. Запрашиваем у пользователя сколько фильмов обработать
    print("\n" + "=" * 60)
    print("⚙️ Настройка обработки")
    print("=" * 60)

    print(f"Всего фильмов в CSV: {len(df)}")

    # Опция для обработки всех или части фильмов
    response = input("Сколько фильмов обработать? (введите число или 'all' для всех): ").strip().lower()

    if response == 'all':
        limit = None
        start_from = 0
    else:
        try:
            limit = int(response)
            start_from = 0
        except:
            limit = 10  # По умолчанию 10
            start_from = 0
            print(f"⚠️ Некорректный ввод, обрабатываем {limit} фильмов")

    if limit:
        print(f"🚀 Будет обработано {limit} фильмов")
    else:
        print(f"🚀 Будет обработано ВСЕ фильмы ({len(df)})")

    # 4. Генерируем и сохраняем эмбеддинги
    success, failed = process_embeddings(df, limit=limit, start_from=start_from)

    # 5. Итоги
    print("\n" + "=" * 60)
    print("📊 ИТОГИ ОБРАБОТКИ")
    print("=" * 60)
    print(f"✅ Успешно обработано: {success} фильмов")
    print(f"❌ Не удалось обработать: {failed} фильмов")

    if success > 0:
        print(f"\n🎯 Примеры обработанных фильмов:")
        query = """
        MATCH (m:Movie)
        WHERE m.embedding IS NOT NULL
        RETURN m.id as id, m.title as title, 
               size(m.embedding) as embedding_size,
               m.embedding_timestamp as timestamp
        ORDER BY m.embedding_timestamp DESC
        LIMIT 5
        """

        try:
            with neo4j_driver.session() as session:
                result = session.run(query)
                for record in result:
                    timestamp = record['timestamp'].strftime("%Y-%m-%d %H:%M:%S") if record['timestamp'] else "N/A"
                    print(f"  • {record['title']} (размер: {record['embedding_size']}, время: {timestamp})")
        except Exception as e:
            print(f"⚠️ Не удалось получить примеры: {e}")

    neo4j_driver.close()
    print("\n✨ Обработка завершена!")


if __name__ == "__main__":
    main()