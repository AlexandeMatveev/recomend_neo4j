import streamlit as st
from neo4j import GraphDatabase
from mistralai import Mistral
import json
import networkx as nx
import plotly.graph_objects as go
import matplotlib.pyplot as plt


# Инициализация
@st.cache_resource
def init_neo4j():
    uri = st.secrets.get("NEO4J_URI", "bolt://localhost:7687")
    username = st.secrets.get("NEO4J_USERNAME", "neo4j")
    password = st.secrets.get("NEO4J_PASSWORD", "password")
    try:
        return GraphDatabase.driver(uri, auth=(username, password))
    except:
        return None


@st.cache_resource
def init_mistral():
    api_key = st.secrets.get("MISTRAL_API_KEY", "your_key")
    try:
        return Mistral(api_key=api_key)
    except:
        return None


# Запросы к Neo4j
def run_query(tx, query, params=None):
    return [record.data() for record in tx.run(query, params or {})]


def get_all_movies(driver):
    with driver.session() as session:
        query = """
        MATCH (m:Movie)
        RETURN m.id as id, m.title as title,
               m.overview as overview, m.release_date as release_date,
               m.vote_average as rating, m.popularity as popularity,
               m.genre as genre
        LIMIT 100
        """
        return session.execute_read(run_query, query)


def get_semantic_recs(driver, movie_id, limit=5):
    with driver.session() as session:
        query = """
        MATCH (m:Movie {id: $movie_id})-[s:SEMANTICALLY_SIMILAR]-(rec:Movie)
        RETURN rec.id as id, rec.title as title, 
               COALESCE(s.similarity_score, 0) as score
        LIMIT $limit
        """
        return session.execute_read(run_query, query, {"movie_id": movie_id, "limit": limit})


def get_genre_recs(driver, movie_id, limit=5):
    """Получает рекомендации по жанрам"""
    with driver.session() as session:
        query = """
        MATCH (m:Movie {id: $movie_id})-[:HAS_GENRE]->(g:Genre)<-[:HAS_GENRE]-(rec:Movie)
        WHERE rec.id <> $movie_id
        WITH rec, COUNT(g) as common_genres
        RETURN rec.id as id, rec.title as title, rec.genre as genre,
               rec.vote_average as rating, rec.popularity as popularity,
               common_genres
        ORDER BY common_genres DESC, rec.popularity DESC
        LIMIT $limit
        """
        return session.execute_read(run_query, query, {"movie_id": movie_id, "limit": limit})


def get_movie_genres(driver, movie_id):
    """Получает жанры фильма"""
    with driver.session() as session:
        query = """
        MATCH (m:Movie {id: $movie_id})-[:HAS_GENRE]->(g:Genre)
        RETURN g.name as name
        """
        return session.execute_read(run_query, query, {"movie_id": movie_id})


def get_genre_graph_data(driver, limit=30):
    """Получает данные для графа жанров"""
    with driver.session() as session:
        # Получаем связи между фильмами через жанры
        query = """
        MATCH (m1:Movie)-[:HAS_GENRE]->(g:Genre)<-[:HAS_GENRE]-(m2:Movie)
        WHERE m1.id < m2.id
        WITH m1, m2, COUNT(g) as common_genres
        WHERE common_genres > 0
        RETURN m1.id as id1, m1.title as title1, m1.genre as genre1,
               m2.id as id2, m2.title as title2, m2.genre as genre2,
               common_genres as weight
        ORDER BY common_genres DESC
        LIMIT $limit
        """
        return session.execute_read(run_query, query, {"limit": limit})


def get_all_genres(driver):
    """Получает все жанры"""
    with driver.session() as session:
        query = """
        MATCH (g:Genre)
        RETURN g.name as name
        ORDER BY g.name
        """
        return session.execute_read(run_query, query)


def get_movies_by_genre(driver, genre_name, limit=10):
    """Получает фильмы по жанру"""
    with driver.session() as session:
        query = """
        MATCH (m:Movie)-[:HAS_GENRE]->(g:Genre {name: $genre_name})
        RETURN m.id as id, m.title as title, m.genre as genre,
               m.vote_average as rating, m.popularity as popularity
        ORDER BY m.popularity DESC
        LIMIT $limit
        """
        return session.execute_read(run_query, query, {"genre_name": genre_name, "limit": limit})


def get_graph_data(driver, limit=20, similarity_threshold=0.7):
    """Получает данные для визуализации графа семантических связей"""
    with driver.session() as session:
        query = """
        MATCH (m1:Movie)-[r:SEMANTICALLY_SIMILAR]-(m2:Movie)
        WHERE r.similarity_score > $threshold
        RETURN m1.id as id1, m1.title as title1, 
               m2.id as id2, m2.title as title2,
               r.similarity_score as weight
        ORDER BY r.similarity_score DESC
        LIMIT $limit
        """
        return session.execute_read(run_query, query, {"limit": limit, "threshold": similarity_threshold})


# Функции для создания графов
def create_similarity_graph(graph_data):
    """Создает визуализацию графа схожести фильмов"""
    G = nx.Graph()

    for record in graph_data:
        node1 = record['id1']
        node2 = record['id2']
        weight = record.get('weight', 0) or 0

        # Добавляем узлы с атрибутами
        if not G.has_node(node1):
            G.add_node(node1, label=record.get('title1', str(node1)), type='movie')
        if not G.has_node(node2):
            G.add_node(node2, label=record.get('title2', str(node2)), type='movie')

        # Добавляем ребро с весом
        if weight > 0:
            G.add_edge(node1, node2, weight=weight, type='semantic')

    return G


def create_genre_graph(graph_data):
    """Создает визуализацию графа жанровых связей"""
    G = nx.Graph()

    for record in graph_data:
        node1 = record['id1']
        node2 = record['id2']
        weight = record.get('weight', 0) or 0

        # Добавляем узлы с атрибутами
        if not G.has_node(node1):
            G.add_node(node1,
                       label=record.get('title1', str(node1)),
                       type='movie',
                       genre=record.get('genre1', ''))
        if not G.has_node(node2):
            G.add_node(node2,
                       label=record.get('title2', str(node2)),
                       type='movie',
                       genre=record.get('genre2', ''))

        # Добавляем ребро с весом (количество общих жанров)
        if weight > 0:
            G.add_edge(node1, node2, weight=weight, type='genre')

    return G


def plot_interactive_graph(G, title='Граф связей', color_by='type'):
    """Создает интерактивный граф с Plotly"""
    if len(G.nodes()) == 0:
        return None

    # Позиционирование узлов
    pos = nx.spring_layout(G, k=2, iterations=100)

    # Координаты узлов
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        node_data = G.nodes[node]
        label = node_data.get('label', str(node))
        node_text.append(f"{label}")

        # Цвет в зависимости от типа или жанра
        if color_by == 'type':
            if node_data.get('type') == 'movie':
                node_color.append('#1f77b4')  # синий для фильмов
                node_size.append(20)
            else:
                node_color.append('#ff7f0e')  # оранжевый для жанров
                node_size.append(15)
        else:
            node_color.append('#2ca02c')  # зеленый по умолчанию
            node_size.append(15)

    # Координаты ребер
    edge_x = []
    edge_y = []
    edge_width = []

    for edge in G.edges(data=True):
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

        # Толщина линии в зависимости от веса
        weight = edge[2].get('weight', 1)
        edge_width.extend([weight * 3, weight * 3, None])

    # Создаем линии ребер
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines')

    # Создаем узлы
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        text=node_text,
        textposition="top center",
        hoverinfo='text',
        marker=dict(
            color=node_color,
            size=node_size,
            line_width=2))

    fig = go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(
                        title=title,
                        titlefont_size=16,
                        showlegend=False,
                        hovermode='closest',
                        margin=dict(b=20, l=5, r=5, t=40),
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))

    # Добавляем аннотации для весов ребер (если мало узлов)
    if len(G.nodes()) < 15:
        for edge in G.edges(data=True):
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            weight = edge[2].get('weight', 0)

            # Позиция метки - середина ребра
            mid_x = (x0 + x1) / 2
            mid_y = (y0 + y1) / 2

            fig.add_annotation(
                x=mid_x,
                y=mid_y,
                text=f"{weight:.2f}",
                showarrow=False,
                font=dict(size=10, color="gray")
            )

    return fig


# AI функции
def analyze_with_mistral(client, movie_title, recs, rec_type="семантические"):
    if not client:
        return "Mistral не доступен"
    try:
        recs_str = ", ".join([f"{r['title']}" for r in recs[:3]])

        response = client.chat.complete(
            model="mistral-small-latest",
            messages=[{
                "role": "user",
                "content": f"Проанализируй фильм '{movie_title}' и его {rec_type} рекомендации: {recs_str}. \
                          Напиши краткий анализ (2-3 предложения) почему эти фильмы рекомендованы."
            }]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Ошибка AI: {str(e)}"


def analyze_genre_mix(client, movie_title, genres, recommendations):
    """Анализ жанровой смеси фильма"""
    if not client:
        return "Mistral не доступен"
    try:
        genres_str = ", ".join(genres)
        recs_str = ", ".join([r['title'] for r in recommendations[:3]])

        response = client.chat.complete(
            model="mistral-small-latest",
            messages=[{
                "role": "user",
                "content": f"Фильм '{movie_title}' имеет жанры: {genres_str}. \
                          На основе этих жанров рекомендованы фильмы: {recs_str}. \
                          Проанализируй жанровую структуру и объясни, почему эти рекомендации уместны."
            }]
        )
        return response.choices[0].message.content
    except:
        return "Ошибка AI анализа жанров"


# Основное приложение
def main():
    st.title("🎬 Фильмы + Mistral AI + Графы связей")

    driver = init_neo4j()
    mistral = init_mistral()

    if not driver:
        st.error("Нет подключения к Neo4j")
        return

    movies = get_all_movies(driver)
    if not movies:
        st.warning("Нет фильмов в базе")
        return

    # Получаем все жанры для выбора
    all_genres_data = get_all_genres(driver)
    all_genres = [g['name'] for g in all_genres_data] if all_genres_data else []

    # Вкладки
    tab1, tab2, tab3, tab4 = st.tabs(["Рекомендации", "По жанрам", "Граф семантических связей", "Граф жанровых связей"])

    with tab1:
        # Выбор фильма
        movie_titles = [m['title'] for m in movies]
        selected = st.selectbox("Выберите фильм:", movie_titles, key="tab1_select")

        # Находим ID выбранного
        movie_id = next((m['id'] for m in movies if m['title'] == selected), None)

        if movie_id:
            # Получаем жанры фильма
            movie_genres_data = get_movie_genres(driver, movie_id)
            movie_genres = [g['name'] for g in movie_genres_data] if movie_genres_data else []

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("🎭 Жанры фильма:")
                if movie_genres:
                    for genre in movie_genres:
                        st.write(f"• {genre}")
                else:
                    st.write("Жанры не указаны")

            # Получаем рекомендации
            semantic_recs = get_semantic_recs(driver, movie_id, limit=5)
            genre_recs = get_genre_recs(driver, movie_id, limit=5)

            with col2:
                st.subheader("🧠 Семантические рекомендации:")
                if semantic_recs:
                    for rec in semantic_recs:
                        score = rec.get('score', 0)
                        st.write(f"📽 {rec['title']}")
                        st.caption(f"Сходство: {score:.2f}")
                else:
                    st.write("Нет семантических рекомендаций")

                if mistral and semantic_recs and st.button("🤖 Анализ семантики", key="semantic_btn"):
                    with st.spinner("Анализирую семантику..."):
                        analysis = analyze_with_mistral(mistral, selected, semantic_recs, "семантические")
                        st.info(analysis)

            with col3:
                st.subheader("🎭 Рекомендации по жанрам:")
                if genre_recs:
                    for rec in genre_recs:
                        common = rec.get('common_genres', 0)
                        genre_list = rec.get('genre', '')
                        st.write(f"🎬 {rec['title']}")
                        if genre_list:
                            st.caption(f"Жанры: {genre_list}")
                        st.caption(f"Общих жанров: {common}")
                else:
                    st.write("Нет рекомендаций по жанрам")

                if mistral and genre_recs and movie_genres and st.button("🤖 Анализ жанров", key="genre_btn"):
                    with st.spinner("Анализирую жанры..."):
                        analysis = analyze_genre_mix(mistral, selected, movie_genres, genre_recs)
                        st.info(analysis)

    with tab2:
        st.subheader("Поиск фильмов по жанрам")

        col1, col2 = st.columns(2)

        with col1:
            # Выбор жанра
            if all_genres:
                selected_genre = st.selectbox("Выберите жанр:", all_genres, key="tab2_select")

                if selected_genre:
                    # Получаем фильмы по жанру
                    genre_movies = get_movies_by_genre(driver, selected_genre, limit=10)

                    if genre_movies:
                        st.subheader(f"🎬 Фильмы в жанре '{selected_genre}':")
                        for movie in genre_movies:
                            rating = movie.get('rating', 0)
                            st.write(f"• **{movie['title']}**")
                            st.caption(f"Рейтинг: ⭐ {rating:.1f}")
                    else:
                        st.info(f"Нет фильмов в жанре '{selected_genre}'")
            else:
                st.warning("В базе нет информации о жанрах")

        with col2:
            # Статистика жанров
            if all_genres:
                st.subheader("📊 Статистика по жанрам")
                st.write(f"Всего жанров в базе: **{len(all_genres)}**")

                # Показываем популярные жанры
                st.subheader("Популярные жанры:")
                for i, genre in enumerate(all_genres[:10], 1):
                    st.write(f"{i}. {genre}")

    with tab3:
        st.subheader("Визуализация семантических связей")

        # Настройки графа
        col_threshold, col_limit = st.columns(2)
        with col_threshold:
            threshold = st.slider("Порог сходства", 0.0, 1.0, 0.7, 0.05)
        with col_limit:
            limit = st.slider("Лимит связей", 10, 100, 30, 10)

        # Получаем данные для графа
        graph_data = get_graph_data(driver, limit=limit, similarity_threshold=threshold)

        if graph_data:
            # Создаем граф
            G = create_similarity_graph(graph_data)

            # Статистика графа
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Узлов (фильмов)", len(G.nodes()))
            with col2:
                st.metric("Связей", len(G.edges()))
            with col3:
                if G.edges():
                    avg_weight = sum([G[u][v]['weight'] for u, v in G.edges()]) / len(G.edges())
                    st.metric("Среднее сходство", f"{avg_weight:.3f}")

            # Визуализация графа
            fig = plot_interactive_graph(G, title=f'Граф семантических связей (порог: {threshold})')
            if fig:
                st.plotly_chart(fig, use_container_width=True)

            # Таблица данных
            with st.expander("📋 Показать данные связей"):
                sorted_data = sorted(graph_data, key=lambda x: x.get('weight', 0), reverse=True)
                for record in sorted_data:
                    st.write(
                        f"**{record.get('title1')}** ↔ **{record.get('title2')}** (сходство: {record.get('weight', 0):.3f})")
        else:
            st.info("""
            **Нет данных для построения графа семантических связей.**

            Возможные причины:
            1. Связи SEMANTICALLY_SIMILAR еще не созданы
            2. Порог сходства слишком высокий (попробуйте снизить)
            3. В базе недостаточно фильмов со связями
            """)

    with tab4:
        st.subheader("Визуализация жанровых связей")

        # Настройки графа
        genre_limit = st.slider("Лимит связей для графа жанров", 10, 50, 20, 5, key="genre_graph_limit")

        # Получаем данные для графа жанров
        genre_graph_data = get_genre_graph_data(driver, limit=genre_limit)

        if genre_graph_data:
            # Создаем граф
            G_genre = create_genre_graph(genre_graph_data)

            # Статистика графа
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Узлов (фильмов)", len(G_genre.nodes()))
            with col2:
                st.metric("Жанровых связей", len(G_genre.edges()))
            with col3:
                if G_genre.edges():
                    avg_common_genres = sum([G_genre[u][v]['weight'] for u, v in G_genre.edges()]) / len(
                        G_genre.edges())
                    st.metric("Среднее общих жанров", f"{avg_common_genres:.1f}")

            # Визуализация графа
            fig_genre = plot_interactive_graph(G_genre, title='Граф жанровых связей между фильмами', color_by='type')
            if fig_genre:
                st.plotly_chart(fig_genre, use_container_width=True)

            # Анализ кластеров по жанрам
            with st.expander("🔍 Анализ жанровых кластеров"):
                if G_genre.nodes():
                    # Группируем фильмы по жанрам
                    genre_groups = {}
                    for node, data in G_genre.nodes(data=True):
                        genres = data.get('genre', '')
                        if genres:
                            # Берем первый жанр для простоты
                            first_genre = genres.split(',')[0].strip() if ',' in genres else genres.strip()
                            if first_genre:
                                if first_genre not in genre_groups:
                                    genre_groups[first_genre] = []
                                genre_groups[first_genre].append(data.get('label', str(node)))

                    st.subheader("Фильмы по основным жанрам:")
                    for genre, films in list(genre_groups.items())[:10]:
                        st.write(f"**{genre}** ({len(films)} фильмов):")
                        for film in films[:5]:
                            st.write(f"  • {film}")
                        if len(films) > 5:
                            st.write(f"  ... и еще {len(films) - 5}")

            # Таблица данных
            with st.expander("📋 Показать данные жанровых связей"):
                sorted_genre_data = sorted(genre_graph_data, key=lambda x: x.get('weight', 0), reverse=True)
                for record in sorted_genre_data:
                    title1 = record.get('title1', 'Неизвестно')
                    title2 = record.get('title2', 'Неизвестно')
                    weight = record.get('weight', 0)
                    genre1 = record.get('genre1', '')
                    genre2 = record.get('genre2', '')

                    st.write(f"**{title1}** ↔ **{title2}**")
                    st.caption(f"Общих жанров: {weight}")
                    if genre1 and genre2:
                        st.caption(f"Жанры: {genre1} | {genre2}")
                    st.markdown("---")
        else:
            st.info("""
            **Нет данных для построения графа жанровых связей.**

            Для создания связей убедитесь, что:
            1. Фильмы имеют связи HAS_GENRE с жанрами
            2. В базе достаточно фильмов с жанрами
            3. Фильмы имеют общие жанры
            """)

    # Общая статистика
    with st.sidebar:
        st.markdown("---")
        st.subheader("📈 Статистика системы")

        if movies:
            st.write(f"**Фильмов в базе:** {len(movies)}")

        if all_genres:
            st.write(f"**Уникальных жанров:** {len(all_genres)}")

        # Тестовая кнопка для создания связей
        if st.button("🔄 Проверить связи", type="secondary"):
            with st.spinner("Проверяю..."):
                # Проверяем наличие связей
                semantic_count = len(get_graph_data(driver, limit=1, similarity_threshold=0))
                genre_count = len(get_genre_graph_data(driver, limit=1))

                if semantic_count > 0:
                    st.success(f"✅ Семантических связей: {semantic_count}")
                else:
                    st.warning("⚠️ Нет семантических связей")

                if genre_count > 0:
                    st.success(f"✅ Жанровых связей: {genre_count}")
                else:
                    st.warning("⚠️ Нет жанровых связей")


if __name__ == "__main__":
    main()