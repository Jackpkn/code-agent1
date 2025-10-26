# CodePilot Server

https://github.com/user-attachments/assets/9bc8753c-0958-449d-bfbb-a70baab01611



A high-performance API server for code analysis and generation, built with FastAPI and integrated with Google Cloud services.

## Features

- 🚀 FastAPI-based server with streaming support
- 🤖 AI-powered code analysis and generation
- 🔄 Session management for multi-turn conversations
- 🔒 Secure repository access validation
- ✅ Plan approval workflow
- 📊 Health monitoring and system information

## Prerequisites

- Python 3.11+
- Google Cloud SDK (for Google Cloud services)
- Required Python packages (see [Installation](#installation))

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Jackpkn/code-agent1
   cd google_adk
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r my_agent/requirement.txt
   ```

## Configuration

1. Configure environment variables (if needed) in a `.env` file:
   ```env
   GOOGLE_API_KEY=""
   ```

## Running the Server

Start the development server:
```bash
uvicorn my_agent.server:app --reload
```

The server will be available at `http://127.0.0.1:8000`

## API Endpoints

- `POST /chat/stream` - Stream chat responses
- `POST /chat` - Standard chat endpoint
- `GET /health` - Health check and system info
- `GET /sessions` - List active sessions
- `DELETE /sessions/{session_id}` - Delete a session
- `POST /sessions/{session_id}/approve` - Approve a plan
- `POST /sessions/{session_id}/reject` - Reject a plan

## Development

### Code Structure

- `my_agent/`
  - `server.py` - Main FastAPI application and endpoints
  - `agent.py` - Core agent implementation
  - `tools.py` - Utility functions and tools
  - `requirement.txt` - Project dependencies


## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Support

For support, please open an issue in the repository.

---

*This project is built with ❤️ and FastAPI*
