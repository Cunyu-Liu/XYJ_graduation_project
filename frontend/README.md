# Construction Safety VLM Frontend

React-based frontend for the Construction Safety Vision-Language Model system.

## Tech Stack

- React 18
- TypeScript
- Ant Design 5
- ECharts 5
- Three.js (3D visualization)
- Zustand (State management)
- Axios (HTTP client)

## Project Structure

```
src/
├── components/       # Reusable UI components
│   ├── DetectionCanvas.tsx      # Canvas-based detection visualization
│   ├── SafetyReportCard.tsx     # 5-tuple safety report display
│   ├── VideoStream.tsx          # Real-time video with overlay
│   ├── KnowledgeGraph3D.tsx     # 3D regulation knowledge graph
│   ├── CostCalculator.tsx       # ROI calculator
│   └── ErrorBoundary.tsx        # Error handling
├── pages/           # Page-level components
│   ├── DetectionPage.tsx        # Single image detection
│   ├── RealtimePage.tsx         # Real-time monitoring
│   ├── KnowledgePage.tsx        # Knowledge base visualization
│   └── CostPage.tsx             # Cost-benefit analysis
├── hooks/           # Custom React hooks
│   ├── useWebSocket.ts          # WebSocket connection management
│   └── useDetection.ts          # Detection workflow hook
├── services/        # API services
│   └── api.ts                   # Axios-based API client
├── store/           # Zustand state stores
│   └── useStore.ts              # Global state management
├── types/           # TypeScript type definitions
│   └── api.ts                   # API types matching backend
├── utils/           # Utility functions
│   ├── canvas.ts                # Canvas drawing utilities
│   └── format.ts                # Data formatting utilities
├── App.tsx          # Main app component with routing
└── index.tsx        # Application entry point
```

## Getting Started

### Prerequisites

- Node.js 18+
- npm or yarn

### Installation

```bash
npm install
```

### Configuration

Create `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Edit `.env` to configure API endpoints:

```
REACT_APP_API_URL=http://localhost:8000
REACT_APP_WS_URL=ws://localhost:8000/ws
```

### Development

```bash
npm start
```

Runs the app in development mode on http://localhost:3000

### Production Build

```bash
npm run build
```

Builds the app for production to the `build` folder.

## Features

### Page 1: Single Image Detection (/detection)
- Image upload with drag-and-drop
- Canvas-based detection visualization
- Zoom and pan support
- Five-tuple safety report display
- PDF/JSON export

### Page 2: Real-time Monitoring (/realtime)
- WebSocket-based real-time updates
- Multi-camera video grid
- Risk event timeline
- Browser notifications for alerts

### Page 3: Knowledge Base (/knowledge)
- 3D force-directed graph of regulations
- Semantic search with natural language
- Regulation detail view

### Page 4: Cost Analysis (/cost-analysis)
- ROI calculator
- Cost comparison charts
- Model performance comparison
- Break-even analysis

## Design System

### Colors
- Primary: #1E3A8A (Safety Blue)
- Success: #16A34A (Green)
- Warning: #CA8A04 (Yellow)
- Error: #DC2626 (Red)
- Background: #F8FAFC

### Risk Level Colors
- Critical: #DC2626
- High: #EA580C
- Medium: #CA8A04
- Low: #16A34A

## API Integration

The frontend integrates with the FastAPI backend through:
- REST API for detection and data queries
- WebSocket for real-time updates
- HTTP streaming for video feeds

## Browser Support

- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

## License

MIT License - See LICENSE file for details
