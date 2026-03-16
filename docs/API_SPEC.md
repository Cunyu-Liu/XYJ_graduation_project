# API Specification

## Overview

Base URL: `http://localhost:8000`

OpenAPI documentation is available at `/docs` when the server is running.

## Authentication

Currently, the API does not require authentication. For production deployment,
add API key authentication in `src/api/main.py`.

## Endpoints

### Health Check

```http
GET /health
```

Check server health and model loading status.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": true,
  "gpu_memory": {
    "gpu_0": 4.2
  },
  "version": "1.0.0"
}
```

### Detect Hazards

```http
POST /api/v1/detect
Content-Type: multipart/form-data
```

Detect safety hazards in an uploaded image.

**Parameters:**
- `file` (required): Image file (JPEG/PNG, max 50MB)

**Response:**
```json
{
  "detection_id": "uuid",
  "timestamp": "2024-03-10T12:00:00",
  "evidence_location": [
    {
      "type": "person",
      "bbox": [100, 200, 50, 80],
      "confidence": 0.95
    }
  ],
  "rule_chain": ["JGJ80-2016-4.1.1"],
  "risk_level": 3,
  "risk_level_name": "HIGH",
  "rectification_suggestion": "建议内容",
  "clause_references": [
    {
      "regulation_id": "JGJ80-2016-4.1.1",
      "text": "条文内容",
      "source": "JGJ 80-2016",
      "confidence": 0.92,
      "reference_uncertain": false
    }
  ],
  "confidence": 0.89,
  "metadata": {}
}
```

### Explain Risk

```http
POST /api/v1/explain
Content-Type: application/json
```

Get detailed explanation for a specific risk.

**Request Body:**
```json
{
  "risk_id": "risk_123",
  "include_regulations": true,
  "detail_level": "standard"
}
```

**Response:**
```json
{
  "risk_id": "risk_123",
  "explanation": "详细解释内容...",
  "regulations": [
    {
      "regulation_id": "JGJ80-2016-4.1.1",
      "text": "条文内容",
      "source": "JGJ 80-2016",
      "confidence": 0.92,
      "reference_uncertain": false
    }
  ],
  "related_cases": ["case_001", "case_002"]
}
```

### Search Regulations

```http
GET /api/v1/regulations/search?query=临边作业&risk_type=高处坠落&limit=5
```

Search safety regulations by query.

**Query Parameters:**
- `query` (required): Search query string
- `risk_type` (optional): Filter by risk type
- `limit` (optional): Maximum results (default: 5)

**Response:**
```json
{
  "query": "临边作业",
  "results": [
    {
      "id": "JGJ80-2016-4.1.1",
      "text": "条文内容",
      "source": "JGJ 80-2016",
      "confidence_score": 0.92,
      "reference_uncertain": false
    }
  ]
}
```

## Error Responses

### 400 Bad Request
```json
{
  "detail": "Invalid file type. Only JPEG and PNG are supported."
}
```

### 503 Service Unavailable
```json
{
  "detail": "Model not loaded. Please try again later."
}
```

### 500 Internal Server Error
```json
{
  "detail": "Detection failed: [error details]"
}
```

## Rate Limiting

For production deployment, implement rate limiting:

```python
from fastapi import Request
from slowapi import Limiter

limiter = Limiter(key_func=lambda: "global")

@app.post("/api/v1/detect")
@limiter.limit("10/minute")
async def detect_hazards(request: Request, file: UploadFile):
    ...
```

## Example Usage

### cURL

```bash
# Health check
curl http://localhost:8000/health

# Detect hazards
curl -X POST "http://localhost:8000/api/v1/detect" \
  -F "file=@scene.jpg"

# Explain risk
curl -X POST "http://localhost:8000/api/v1/explain" \
  -H "Content-Type: application/json" \
  -d '{"risk_id": "risk_123", "detail_level": "detailed"}'
```

### Python

```python
import requests

# Detect hazards
with open("scene.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/detect",
        files={"file": f}
    )
report = response.json()

# Explain risk
response = requests.post(
    "http://localhost:8000/api/v1/explain",
    json={"risk_id": "risk_123"}
)
explanation = response.json()
```

### JavaScript

```javascript
// Detect hazards
const formData = new FormData();
formData.append('file', fileInput.files[0]);

fetch('http://localhost:8000/api/v1/detect', {
  method: 'POST',
  body: formData
})
.then(response => response.json())
.then(data => console.log(data));
```

## WebSocket (Future)

Real-time streaming will be supported via WebSocket:

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/detect');

ws.onopen = () => {
  ws.send(JSON.stringify({type: 'start_stream'}));
};

ws.onmessage = (event) => {
  const detection = JSON.parse(event.data);
  console.log(detection);
};
```
