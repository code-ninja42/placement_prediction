from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pickle
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = pickle.load(open("model.pkl", "rb"))

@app.get("/")
def home():
    return {
        "message": "Placement prediction API is working"
    }

@app.post("/predict")
def predict(data: dict):

    cgpa = float(data["CGPA"])
    internships = float(data["Internships"])
    projects = float(data["Projects"])
    aptitude = float(data["AptitudeScore"])
    communication = float(data["CommunicationSkills"])
    backlogs = float(data["Backlogs"])
    attendance = float(data["Attendance"])
    certification = float(data["Certification"])
    placement_training = float(data["PlacementTraining"])
    ssc = float(data["SSC_Percentage"])
    hsc = float(data["HSC_Percentage"])

    new_data = pd.DataFrame(
        [[
            cgpa,
            internships,
            projects,
            aptitude,
            communication,
            backlogs,
            attendance,
            certification,
            placement_training,
            ssc,
            hsc
        ]],
        columns=[
            "CGPA",
            "Internships",
            "Projects",
            "AptitudeScore",
            "CommunicationSkills",
            "Backlogs",
            "Attendance",
            "Certification",
            "PlacementTraining",
            "SSC_Percentage",
            "HSC_Percentage"
        ]
    )

    prediction = model.predict(new_data)

    result = "Placed" if prediction[0] == 1 else "Not Placed"

    return {
        "prediction": result
    }