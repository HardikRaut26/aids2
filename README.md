## Student Success Prediction - Training, API, and Frontend

### 1) Train the model

Prereqs: Python 3.10+, `pip install -r requirements.txt`.

**Full model (all features):**
```bash
python train.py --data StudentPerformanceFactors.csv --output model.joblib
```

**Streamlined model (5 essential features):**
```bash
python train.py --data StudentPerformanceFactors.csv --output model_streamlined.joblib --streamlined
```

The streamlined model uses only the most important features:
- Hours_Studied, Previous_Scores, Attendance, Sleep_Hours, Age

### 2) Run the Flask API

**For full model:**
```bash
set MODEL_PATH=model.joblib
python server.py
```

**For streamlined model:**
```bash
set MODEL_PATH=model_streamlined.joblib
python server.py
```

# API at http://localhost:5000
# Health: GET /health
# Predict: POST /predict with JSON body of feature keys

Example request (streamlined model):

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Hours_Studied": 20,
    "Previous_Scores": 80,
    "Attendance": 85,
    "Sleep_Hours": 7,
    "Age": 16
  }'
```

### 3) Frontend (Vite + React)

Prereqs: Node 18+.

```bash
npm install
set VITE_API_BASE=http://localhost:5000
npm run dev
# Open the printed URL (default http://localhost:5173)
```

### Requirements

`requirements.txt` contains Python dependencies. Install with:

```bash
pip install -r requirements.txt
```


