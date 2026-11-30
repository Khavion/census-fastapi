from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

HIGH_EARNER = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Wife",
    "race": "White",
    "sex": "Female",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

LOW_EARNER = {
    "age": 23,
    "workclass": "Private",
    "fnlgt": 122272,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Never-married",
    "occupation": "Handlers-cleaners",
    "relationship": "Own-child",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 30,
    "native-country": "United-States",
}


def test_get_root_returns_welcome():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {
        "message": "Welcome to the Census Salary Classifier API!"
    }


def test_post_predicts_above_50k():
    r = client.post("/predict", json=HIGH_EARNER)
    assert r.status_code == 200
    assert r.json() == {"salary": ">50K"}


def test_post_predicts_at_or_below_50k():
    r = client.post("/predict", json=LOW_EARNER)
    assert r.status_code == 200
    assert r.json() == {"salary": "<=50K"}


def test_post_rejects_missing_field():
    bad = dict(LOW_EARNER)
    bad.pop("education-num")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
