import importlib

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


# ==========================================
# Configuration de la base de test
# ==========================================

@pytest.fixture
def client(tmp_path, monkeypatch):

    database_url = (
        f"sqlite:///{tmp_path / 'test_scrolitok.db'}"
    )

    # Configuration réservée aux tests
    monkeypatch.setenv("DATABASE_URL", database_url)

    monkeypatch.setenv(
        "SECRET_KEY",
        "scrolitok-test-key-only-0123456789abcdef"
    )

    monkeypatch.setenv("ALGORITHM", "HS256")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")

    # Importation après configuration de l'environnement
    main_module = importlib.import_module("app.main")
    database_module = importlib.import_module("app.database")

    from app.models import Video

    from app.routes import videos as video_routes

    app = main_module.app

    # Création d'une base indépendante
    test_engine = create_engine(
        database_url,
        connect_args={
            "check_same_thread": False
        }
    )

    # Activer les clés étrangères
    @event.listens_for(test_engine, "connect")
    def enable_foreign_keys(connection, record):

        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False
    )

    # Remplacer la session normale
    def override_get_db():

        db = TestingSessionLocal()

        try:
            yield db

        except Exception:
            db.rollback()
            raise

        finally:
            db.close()

    # Remplacer également le moteur utilisé
    # par lifespan et /health
    monkeypatch.setattr(
        main_module,
        "engine",
        test_engine
    )

    monkeypatch.setattr(
        database_module,
        "engine",
        test_engine
    )

    monkeypatch.setattr(
        database_module,
        "SessionLocal",
        TestingSessionLocal
    )

    monkeypatch.setitem(
        app.dependency_overrides,
        database_module.get_db,
        override_get_db
    )

    # Par défaut, tester sans dépendre
    # du moteur réel d'Abdelhadi
    monkeypatch.setattr(
        video_routes,
        "load_recommender",
        lambda: None
    )

    try:

        with TestClient(app) as test_client:

            # Le lifespan crée les tables

            with TestingSessionLocal() as db:

                db.add_all([
                    Video(
                        video_id="demo_001",
                        title="Football Skills",
                        description="Football training",
                        category="Sport",
                        tags=["football", "sport"],
                        duration_seconds=30.0,
                        video_url="/assets/videos/football.mp4",
                        thumbnail_url=None,
                        source_url="https://example.com/football",
                        license="Test only"
                    ),

                    Video(
                        video_id="demo_002",
                        title="Learn Python",
                        description="Python programming",
                        category="Technology",
                        tags=["python", "coding"],
                        duration_seconds=60.0,
                        video_url="/assets/videos/python.mp4",
                        thumbnail_url=None,
                        source_url="https://example.com/python",
                        license="Test only"
                    ),

                    Video(
                        video_id="demo_003",
                        title="Moroccan Food",
                        description="Cooking recipe",
                        category="Cooking",
                        tags=["food", "cooking"],
                        duration_seconds=40.0,
                        video_url="/assets/videos/cooking.mp4",
                        thumbnail_url=None,
                        source_url="https://example.com/cooking",
                        license="Test only"
                    )
                ])

                db.commit()

            yield test_client

    finally:

        test_engine.dispose()


# ==========================================
# Fonctions utilitaires
# ==========================================

def register_user(client, name="test_user"):

    return client.post(
        "/api/auth/register",
        json={
            "username": name,
            "email": f"{name}@example.com",
            "password": "ScroliTok123!"
        }
    )


def login_user(client, name="test_user"):

    return client.post(
        "/api/auth/login",
        json={
            "email": f"{name}@example.com",
            "password": "ScroliTok123!"
        }
    )


def create_authenticated_user(
    client,
    name="test_user"
):

    register = register_user(client, name)

    assert register.status_code == 201

    login = login_user(client, name)

    assert login.status_code == 200

    token = login.json()["access_token"]

    return {
        "Authorization": f"Bearer {token}"
    }


def make_event(
    event_type="view",
    video_id="demo_001",
    watch_time=25.0,
    duration=30.0
):

    return {
        "event_id": str(uuid4()),
        "video_id": video_id,
        "event_type": event_type,
        "watch_time": watch_time,
        "video_duration": duration,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }


@pytest.fixture
def auth_headers(client):

    return create_authenticated_user(client)


# ==========================================
# Tests généraux
# ==========================================

def test_home(client):

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["application"] == "ScroliTok"


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "database": "connected"
    }


# ==========================================
# Tests d'inscription
# ==========================================

def test_register_success(client):

    response = register_user(client)

    assert response.status_code == 201

    data = response.json()

    assert data["username"] == "test_user"

    assert data["email"] == "test_user@example.com"

    assert "password" not in data

    assert "password_hash" not in data


def test_register_duplicate(client):

    first = register_user(client)

    second = register_user(client)

    assert first.status_code == 201

    assert second.status_code == 409


@pytest.mark.parametrize(
    "payload",
    [
        {
            "username": "user",
            "email": "invalid_email",
            "password": "ScroliTok123!"
        },
        {
            "username": "user",
            "email": "user@example.com",
            "password": "123"
        },
        {
            "username": "a",
            "email": "user@example.com",
            "password": "ScroliTok123!"
        }
    ]
)
def test_register_invalid_data(client, payload):

    response = client.post(
        "/api/auth/register",
        json=payload
    )

    assert response.status_code == 422


# ==========================================
# Tests de connexion
# ==========================================

def test_login_success(client):

    register_user(client)

    response = login_user(client)

    assert response.status_code == 200

    data = response.json()

    assert data["access_token"]

    assert data["token_type"] == "bearer"

    assert data["expires_in"] > 0


def test_login_wrong_password(client):

    register_user(client)

    response = client.post(
        "/api/auth/login",
        json={
            "email": "test_user@example.com",
            "password": "wrong-password"
        }
    )

    assert response.status_code == 401


def test_login_unknown_user(client):

    response = login_user(client, "unknown_user")

    assert response.status_code == 401


def test_authenticated_profile(
    client,
    auth_headers
):

    response = client.get(
        "/api/users/me",
        headers=auth_headers
    )

    assert response.status_code == 200

    assert response.json()["username"] == "test_user"


# ==========================================
# Tests de sécurité JWT
# ==========================================

@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/users/me",
        "/api/users/me/history",
        "/api/users/me/likes",
        "/api/users/me/favorites",
        "/api/users/me/interests",
        "/api/videos",
        "/api/videos/feed",
        "/api/dashboard/metrics"
    ]
)
def test_protected_endpoint_without_token(
    client,
    endpoint
):

    response = client.get(endpoint)

    assert response.status_code == 401


def test_invalid_token(client):

    response = client.get(
        "/api/users/me",
        headers={
            "Authorization": "Bearer invalid-token"
        }
    )

    assert response.status_code == 401


def test_expired_token(client, auth_headers):

    import jwt

    from app.security import SECRET_KEY, ALGORITHM

    user = client.get(
        "/api/users/me",
        headers=auth_headers
    ).json()

    expired_token = jwt.encode(
        {
            "sub": str(user["id"]),
            "iat": 1,
            "exp": 2
        },
        SECRET_KEY,
        algorithm=ALGORITHM
    )

    response = client.get(
        "/api/users/me",
        headers={
            "Authorization": f"Bearer {expired_token}"
        }
    )

    assert response.status_code == 401


# ==========================================
# Tests du catalogue vidéo
# ==========================================

def test_video_catalogue(client, auth_headers):

    response = client.get(
        "/api/videos",
        headers=auth_headers
    )

    assert response.status_code == 200

    assert len(response.json()) == 3

    assert response.json()[0]["video_id"] == "demo_001"


def test_video_categories(client, auth_headers):

    response = client.get(
        "/api/videos/categories",
        headers=auth_headers
    )

    assert response.status_code == 200

    assert set(response.json()) == {
        "Sport",
        "Technology",
        "Cooking"
    }


def test_video_details(client, auth_headers):

    response = client.get(
        "/api/videos/demo_002",
        headers=auth_headers
    )

    assert response.status_code == 200

    assert response.json()["title"] == "Learn Python"


def test_video_not_found(client, auth_headers):

    response = client.get(
        "/api/videos/demo_999",
        headers=auth_headers
    )

    assert response.status_code == 404


def test_search_video(client, auth_headers):

    response = client.get(
        "/api/videos/explore",
        params={"search": "python"},
        headers=auth_headers
    )

    assert response.status_code == 200

    videos = response.json()

    assert len(videos) == 1

    assert videos[0]["video_id"] == "demo_002"


def test_filter_category(client, auth_headers):

    response = client.get(
        "/api/videos/explore",
        params={"category": "Sport"},
        headers=auth_headers
    )

    assert response.status_code == 200

    assert len(response.json()) == 1

    assert response.json()[0]["category"] == "Sport"


def test_catalogue_pagination(client, auth_headers):

    response = client.get(
        "/api/videos",
        params={
            "limit": 1,
            "offset": 1
        },
        headers=auth_headers
    )

    assert response.status_code == 200

    assert len(response.json()) == 1

    assert response.json()[0]["video_id"] == "demo_002"


def test_invalid_pagination(client, auth_headers):

    response = client.get(
        "/api/videos",
        params={"limit": 0},
        headers=auth_headers
    )

    assert response.status_code == 422


# ==========================================
# Tests des interactions
# ==========================================

@pytest.mark.parametrize(
    "event_type,watch_time,expected_ratio",
    [
        ("view", 25, 25 / 30),
        ("skip", 2, 2 / 30),
        ("replay", 45, 1.5),
        ("like", 0, 0),
        ("unlike", 0, 0),
        ("favorite", 0, 0),
        ("unfavorite", 0, 0)
    ]
)
def test_interaction_types(
    client,
    auth_headers,
    event_type,
    watch_time,
    expected_ratio
):

    payload = make_event(
        event_type=event_type,
        watch_time=watch_time
    )

    response = client.post(
        "/api/interactions",
        json=payload,
        headers=auth_headers
    )

    assert response.status_code == 200

    data = response.json()

    assert data["event_type"] == event_type

    assert data["watch_ratio"] == pytest.approx(
        expected_ratio
    )

    assert data["duplicate"] is False


def test_interaction_duplicate(
    client,
    auth_headers
):

    payload = make_event()

    first = client.post(
        "/api/interactions",
        json=payload,
        headers=auth_headers
    )

    second = client.post(
        "/api/interactions",
        json=payload,
        headers=auth_headers
    )

    assert first.status_code == 200

    assert second.status_code == 200

    assert first.json()["duplicate"] is False

    assert second.json()["duplicate"] is True

    history = client.get(
        "/api/users/me/history",
        headers=auth_headers
    )

    assert history.status_code == 200

    assert len(history.json()) == 1


def test_event_id_conflict(
    client,
    auth_headers
):

    payload = make_event()

    first = client.post(
        "/api/interactions",
        json=payload,
        headers=auth_headers
    )

    assert first.status_code == 200

    # Même UUID mais action différente
    payload["event_type"] = "like"
    payload["watch_time"] = 0

    response = client.post(
        "/api/interactions",
        json=payload,
        headers=auth_headers
    )

    assert response.status_code == 409


@pytest.mark.parametrize(
    "changes,expected_status",
    [
        ({"watch_time": -5}, 422),
        ({"event_type": "invalid"}, 422),
        ({"event_id": "invalid-uuid"}, 422),
        ({"video_duration": 100}, 422),
        ({"video_id": "demo_999"}, 404)
    ]
)
def test_invalid_interactions(
    client,
    auth_headers,
    changes,
    expected_status
):

    payload = make_event()

    payload.update(changes)

    response = client.post(
        "/api/interactions",
        json=payload,
        headers=auth_headers
    )

    assert response.status_code == expected_status


def test_interaction_without_token(client):

    response = client.post(
        "/api/interactions",
        json=make_event()
    )

    assert response.status_code == 401


# ==========================================
# Tests des likes et favoris
# ==========================================

@pytest.mark.parametrize(
    "add_event,remove_event,endpoint",
    [
        (
            "like",
            "unlike",
            "/api/users/me/likes"
        ),
        (
            "favorite",
            "unfavorite",
            "/api/users/me/favorites"
        )
    ]
)
def test_add_and_remove_reaction(
    client,
    auth_headers,
    add_event,
    remove_event,
    endpoint
):

    # Ajouter
    response = client.post(
        "/api/interactions",
        json=make_event(
            event_type=add_event,
            watch_time=0
        ),
        headers=auth_headers
    )

    assert response.status_code == 200

    # Vérifier l'ajout
    response = client.get(
        endpoint,
        headers=auth_headers
    )

    assert response.status_code == 200

    assert len(response.json()) == 1

    assert response.json()[0]["video_id"] == "demo_001"

    # Ajouter une deuxième fois avec un nouvel UUID
    response = client.post(
        "/api/interactions",
        json=make_event(
            event_type=add_event,
            watch_time=0
        ),
        headers=auth_headers
    )

    assert response.status_code == 200

    # Aucun doublon dans l'état actuel
    response = client.get(
        endpoint,
        headers=auth_headers
    )

    assert len(response.json()) == 1

    # Retirer
    response = client.post(
        "/api/interactions",
        json=make_event(
            event_type=remove_event,
            watch_time=0
        ),
        headers=auth_headers
    )

    assert response.status_code == 200

    # Vérifier la suppression
    response = client.get(
        endpoint,
        headers=auth_headers
    )

    assert response.json() == []


# ==========================================
# Tests de l'historique
# ==========================================

def test_watch_history(client, auth_headers):

    response = client.post(
        "/api/interactions",
        json=make_event(watch_time=27),
        headers=auth_headers
    )

    assert response.status_code == 200

    response = client.get(
        "/api/users/me/history",
        headers=auth_headers
    )

    assert response.status_code == 200

    history = response.json()

    assert len(history) == 1

    assert history[0]["video"]["video_id"] == "demo_001"

    assert history[0]["watch_time"] == 27

    assert history[0]["watch_ratio"] == pytest.approx(0.9)


# ==========================================
# Tests des préférences
# ==========================================

def test_update_interests(client, auth_headers):

    response = client.put(
        "/api/users/me/interests",
        json={
            "interests": [
                "Sport",
                "Technology"
            ]
        },
        headers=auth_headers
    )

    assert response.status_code == 200

    response = client.get(
        "/api/users/me/interests",
        headers=auth_headers
    )

    assert response.status_code == 200

    assert set(
        response.json()["interests"]
    ) == {"Sport", "Technology"}


def test_invalid_interest(client, auth_headers):

    response = client.put(
        "/api/users/me/interests",
        json={"interests": ["UnknownCategory"]},
        headers=auth_headers
    )

    assert response.status_code == 422


def test_clear_interests(client, auth_headers):

    response = client.put(
        "/api/users/me/interests",
        json={"interests": ["Sport"]},
        headers=auth_headers
    )

    assert response.status_code == 200

    response = client.put(
        "/api/users/me/interests",
        json={"interests": []},
        headers=auth_headers
    )

    assert response.status_code == 200

    response = client.get(
        "/api/users/me/interests",
        headers=auth_headers
    )

    assert response.json()["interests"] == []


# ==========================================
# Isolation entre utilisateurs
# ==========================================

def test_user_data_isolation(client):

    headers_a = create_authenticated_user(
        client,
        "user_a"
    )

    headers_b = create_authenticated_user(
        client,
        "user_b"
    )

    # L'utilisateur A regarde, aime
    # et ajoute une vidéo aux favoris
    for event_type, watch_time in [
        ("view", 25),
        ("like", 0),
        ("favorite", 0)
    ]:

        response = client.post(
            "/api/interactions",
            json=make_event(
                event_type=event_type,
                watch_time=watch_time
            ),
            headers=headers_a
        )

        assert response.status_code == 200

    response = client.put(
        "/api/users/me/interests",
        json={"interests": ["Sport"]},
        headers=headers_a
    )

    assert response.status_code == 200

    # Vérifier les données de A et B
    for endpoint in [
        "/api/users/me/history",
        "/api/users/me/likes",
        "/api/users/me/favorites"
    ]:

        response_a = client.get(
            endpoint,
            headers=headers_a
        )

        response_b = client.get(
            endpoint,
            headers=headers_b
        )

        assert response_a.status_code == 200
        assert response_b.status_code == 200

        assert len(response_a.json()) == 1
        assert response_b.json() == []

    response_b = client.get(
        "/api/users/me/interests",
        headers=headers_b
    )

    assert response_b.json()["interests"] == []


# ==========================================
# Tests du dashboard
# ==========================================

def test_dashboard_empty_interactions(
    client,
    auth_headers
):

    response = client.get(
        "/api/dashboard/metrics",
        headers=auth_headers
    )

    assert response.status_code == 200

    data = response.json()
    summary = data["summary"]

    assert summary["total_users"] == 1

    assert summary["total_videos"] == 3

    assert summary["total_interactions"] == 0

    assert summary["avg_watch_ratio"] == 0

    assert data["top_videos"] == []

    assert len(data["daily_interactions"]) == 7

    assert all(
        day["interactions"] == 0
        for day in data["daily_interactions"]
    )


def test_dashboard_metrics(client, auth_headers):

    events = [
        ("view", 25),
        ("skip", 5),
        ("replay", 30),
        ("like", 0),
        ("favorite", 0)
    ]

    for event_type, watch_time in events:

        response = client.post(
            "/api/interactions",
            json=make_event(
                event_type=event_type,
                watch_time=watch_time
            ),
            headers=auth_headers
        )

        assert response.status_code == 200

    response = client.get(
        "/api/dashboard/metrics",
        headers=auth_headers
    )

    assert response.status_code == 200

    data = response.json()
    summary = data["summary"]

    assert summary["total_interactions"] == 5

    assert summary["total_views"] == 2

    assert summary["total_skips"] == 1

    assert summary["total_replays"] == 1

    assert summary["total_likes"] == 1

    assert summary["total_favorites"] == 1

    assert summary["total_watch_time_seconds"] == 60

    assert summary["avg_watch_time_seconds"] == 20

    assert summary["avg_watch_ratio"] == pytest.approx(
        0.6667,
        abs=0.0001
    )

    assert data["top_videos"][0]["video_id"] == "demo_001"

    assert data["top_videos"][0]["views"] == 2

    assert data["top_categories"][0]["category"] == "Sport"


def test_dashboard_period(client, auth_headers):

    response = client.get(
        "/api/dashboard/metrics",
        params={"days": 30},
        headers=auth_headers
    )

    assert response.status_code == 200

    assert len(
        response.json()["daily_interactions"]
    ) == 30


def test_dashboard_invalid_period(
    client,
    auth_headers
):

    response = client.get(
        "/api/dashboard/metrics",
        params={"days": 0},
        headers=auth_headers
    )

    assert response.status_code == 422


# ==========================================
# Tests du feed temporaire
# ==========================================

def test_fallback_feed(client, auth_headers):

    response = client.get(
        "/api/videos/feed",
        params={"limit": 2},
        headers=auth_headers
    )

    assert response.status_code == 200

    feed = response.json()

    assert len(feed) == 2

    assert all(
        video["score"] == 0.0
        for video in feed
    )

    assert all(
        video["reason"]
        == "Catalogue temporaire non personnalise"
        for video in feed
    )


# ==========================================
# Tests d'intégration du moteur
# ==========================================

def test_dynamic_recommender_integration(
    client,
    auth_headers,
    monkeypatch
):

    from app.routes import videos as video_routes

    # Préparer des préférences réelles en SQLite
    response = client.put(
        "/api/users/me/interests",
        json={"interests": ["Technology"]},
        headers=auth_headers
    )

    assert response.status_code == 200

    # Enregistrer un visionnage de Python
    response = client.post(
        "/api/interactions",
        json=make_event(
            video_id="demo_002",
            watch_time=55,
            duration=60
        ),
        headers=auth_headers
    )

    assert response.status_code == 200

    # Capturer les données transmises au moteur
    captured = {}

    def fake_recommender(
        user_id,
        catalogue,
        interactions,
        interests,
        limit=20
    ):

        captured.update({
            "user_id": user_id,
            "catalogue": catalogue,
            "interactions": interactions,
            "interests": interests,
            "limit": limit
        })

        return [
            {
                "video_id": "demo_002",
                "score": 0.95,
                "reason": "Test integration"
            }
        ]

    monkeypatch.setattr(
        video_routes,
        "load_recommender",
        lambda: fake_recommender
    )

    response = client.get(
        "/api/videos/feed",
        params={"limit": 1},
        headers=auth_headers
    )

    assert response.status_code == 200

    feed = response.json()

    assert len(feed) == 1

    assert feed[0]["video_id"] == "demo_002"

    assert feed[0]["title"] == "Learn Python"

    assert feed[0]["score"] == pytest.approx(0.95)

    # Vérifier les données réellement transmises
    assert captured["user_id"] == 1

    assert len(captured["catalogue"]) == 3

    assert captured["interests"] == ["Technology"]

    assert len(captured["interactions"]) == 1

    interaction = captured["interactions"][0]

    assert interaction["video_id"] == "demo_002"

    assert interaction["watch_ratio"] == pytest.approx(
        55 / 60
    )

    assert captured["limit"] == 1


@pytest.mark.parametrize(
    "recommendations",
    [
        [
            {
                "video_id": "demo_999",
                "score": 0.9,
                "reason": "Unknown video"
            }
        ],
        [
            {
                "video_id": "demo_001",
                "score": 2.5,
                "reason": "Invalid score"
            }
        ],
        [
            {
                "video_id": "demo_001",
                "score": 0.9,
                "reason": "First result"
            },
            {
                "video_id": "demo_001",
                "score": 0.8,
                "reason": "Duplicate result"
            }
        ]
    ]
)
def test_invalid_recommender_output(
    client,
    auth_headers,
    monkeypatch,
    recommendations
):

    from app.routes import videos as video_routes

    def invalid_recommender(**kwargs):

        return recommendations

    monkeypatch.setattr(
        video_routes,
        "load_recommender",
        lambda: invalid_recommender
    )

    response = client.get(
        "/api/videos/feed",
        headers=auth_headers
    )

    assert response.status_code == 503


def test_recommender_failure(
    client,
    auth_headers,
    monkeypatch
):

    from app.routes import videos as video_routes

    def broken_recommender(**kwargs):

        raise RuntimeError("Simulated engine failure")

    monkeypatch.setattr(
        video_routes,
        "load_recommender",
        lambda: broken_recommender
    )

    response = client.get(
        "/api/videos/feed",
        headers=auth_headers
    )

    assert response.status_code == 503