"""API contract: health check, frontend page and the list of routes."""

# Every (method, path) the app exposes. If you add, rename or remove an endpoint,
# update this set on purpose: the frontend and the README depend on these paths.
EXPECTED_ROUTES = {
    ("GET", "/api/health"),
    ("POST", "/agent/ask"),
    ("POST", "/chat/ask"),
    ("GET", "/documents"),
    ("POST", "/documents/upload"),
    ("DELETE", "/documents/{doc_id}"),
    ("POST", "/study/flashcards"),
    ("POST", "/study/quiz"),
    ("POST", "/study/summary"),
}


def test_health_check_returns_ok(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_serves_the_frontend_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "<html" in response.text.lower()


def test_openapi_routes_match_the_expected_contract(client):
    paths = client.get("/openapi.json").json()["paths"]
    actual = {(method.upper(), path) for path, operations in paths.items() for method in operations}
    assert actual == EXPECTED_ROUTES