"""FastAPI app that serves the census salary model."""
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.config import CAT_FEATURES, MODEL_DIR
from starter.ml.data import process_data
from starter.ml.model import decode_predictions, inference, load_artifacts

model, encoder, lb = load_artifacts(MODEL_DIR)


class CensusRecord(BaseModel):
    """One person from the census data. Hyphenated columns use aliases."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {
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
            ]
        },
    )

    age: int = Field(..., examples=[52])
    workclass: str = Field(..., examples=["Self-emp-inc"])
    fnlgt: int = Field(..., examples=[287927])
    education: str = Field(..., examples=["HS-grad"])
    education_num: int = Field(..., alias="education-num", examples=[9])
    marital_status: str = Field(
        ..., alias="marital-status", examples=["Married-civ-spouse"]
    )
    occupation: str = Field(..., examples=["Exec-managerial"])
    relationship: str = Field(..., examples=["Wife"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Female"])
    capital_gain: int = Field(..., alias="capital-gain", examples=[15024])
    capital_loss: int = Field(..., alias="capital-loss", examples=[0])
    hours_per_week: int = Field(..., alias="hours-per-week", examples=[40])
    native_country: str = Field(
        ..., alias="native-country", examples=["United-States"]
    )


class Prediction(BaseModel):
    """Model output for one record."""

    salary: Literal["<=50K", ">50K"]


app = FastAPI(
    title="Census Salary Classifier",
    description="Predicts whether income exceeds $50K/yr from census data.",
    version="1.0.0",
)


@app.get("/")
async def welcome() -> dict[str, str]:
    """Greeting on the root path."""
    return {"message": "Welcome to the Census Salary Classifier API!"}


@app.post("/predict")
async def predict(record: CensusRecord) -> Prediction:
    """Run model inference on one census record."""
    df = pd.DataFrame([record.model_dump(by_alias=True)])
    X, _, _, _ = process_data(
        df,
        categorical_features=CAT_FEATURES,
        training=False,
        encoder=encoder,
        lb=lb,
    )
    pred = decode_predictions(lb, inference(model, X))[0]
    return Prediction(salary=pred)
