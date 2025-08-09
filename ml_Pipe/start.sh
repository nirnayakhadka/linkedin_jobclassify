``#!/bin/bash

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

# Default ports
MLFLOW_PORT=5000
AIRFLOW_PORT=8080
FASTAPI_PORT=8000

# Function to print colored output
print_colored() {
    echo -e "${2}${1}${NC}"
}

# Function to print banner
print_banner() {
    echo "=================================================================="
    print_colored "🚀 ML PIPELINE SERVICES LAUNCHER" $BLUE
    echo "=================================================================="
}

# Function to check if port is available
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null ; then
        return 1
    else
        return 0
    fi
}

# Function to find available port
find_available_port() {
    local start_port=$1
    local port=$start_port
    while ! check_port $port; do
        ((port++))
    done
    echo $port
}

# Function to activate virtual environment
activate_venv() {
    if [ -d ".venv" ]; then
        print_colored "📦 Activating .venv virtual environment..." $YELLOW
        source .venv/bin/activate
    elif [ -d "venv" ]; then
        print_colored "📦 Activating venv virtual environment..." $YELLOW
        source venv/bin/activate
    else
        print_colored "⚠️  No virtual environment found. Using system Python..." $YELLOW
    fi
}

# Function to start FastAPI
start_fastapi() {
    print_colored "⚡ Starting FastAPI server..." $PURPLE
    
    # Check if api.py exists
    if [ ! -f "api.py" ]; then
        print_colored "❌ api.py not found in current directory!" $RED
        return 1
    fi
    
    # Check if FastAPI and Uvicorn are installed
    if ! python -c "import fastapi, uvicorn" &> /dev/null; then
        print_colored "❌ FastAPI/Uvicorn not found. Installing..." $RED
        pip install fastapi uvicorn[standard]
    fi
    
    # Find available port for FastAPI
    FASTAPI_PORT=$(find_available_port $FASTAPI_PORT)
    print_colored "⚡ FastAPI will start on port: $FASTAPI_PORT" $GREEN
    
    # Start FastAPI in background
    print_colored "🚀 Starting FastAPI server from api.py..." $YELLOW
    uvicorn api:app --host 0.0.0.0 --port $FASTAPI_PORT --reload &
    FASTAPI_PID=$!
    
    # Wait a moment to check if it started successfully
    sleep 2
    if kill -0 $FASTAPI_PID 2>/dev/null; then
        print_colored "✅ FastAPI server started (PID: $FASTAPI_PID)" $GREEN
        print_colored "🌐 FastAPI URL: http://localhost:$FASTAPI_PORT" $PURPLE
        print_colored "📚 API Docs: http://localhost:$FASTAPI_PORT/docs" $PURPLE
    else
        print_colored "❌ Failed to start FastAPI server" $RED
        return 1
    fi
}

# Function to start MLflow
start_mlflow() {
    print_colored "🔍 Starting MLflow UI..." $BLUE
    
    # Check if MLflow is installed
    if ! command -v mlflow &> /dev/null; then
        print_colored "❌ MLflow not found. Installing..." $RED
        pip install mlflow
    fi
    
    # Create mlruns directory if it doesn't exist
    if [ ! -d "mlruns" ]; then
        print_colored "📁 Creating mlruns directory..." $YELLOW
        mkdir -p mlruns
    fi
    
    # Find available port for MLflow
    MLFLOW_PORT=$(find_available_port $MLFLOW_PORT)
    print_colored "📊 MLflow UI will start on port: $MLFLOW_PORT" $GREEN
    
    # Get absolute path to mlruns
    MLRUNS_PATH=$(pwd)/mlruns
    
    # Start MLflow in background with absolute path
    mlflow ui --host 0.0.0.0 --port $MLFLOW_PORT --backend-store-uri file://${MLRUNS_PATH} &
    MLFLOW_PID=$!
    
    print_colored "✅ MLflow UI started (PID: $MLFLOW_PID)" $GREEN
    print_colored "🌐 MLflow URL: http://localhost:$MLFLOW_PORT" $BLUE
}

# Function to setup Airflow
setup_airflow() {
    print_colored "⚙️  Setting up Airflow..." $BLUE
    
    # Set Airflow home directory
    export AIRFLOW_HOME=$(pwd)/airflow
    
    # Create Airflow directories
    mkdir -p $AIRFLOW_HOME/dags
    mkdir -p $AIRFLOW_HOME/logs
    mkdir -p $AIRFLOW_HOME/plugins
    
    # Check if Airflow is installed
    if ! command -v airflow &> /dev/null; then
        print_colored "❌ Airflow not found. Installing..." $RED
        pip install apache-airflow
    fi
    
    # Initialize Airflow database if not exists
    if [ ! -f "$AIRFLOW_HOME/airflow.db" ]; then
        print_colored "🗄️  Initializing Airflow database..." $YELLOW
        airflow db init
        
        # Create admin user
        print_colored "👤 Creating Airflow admin user..." $YELLOW
        airflow users create \
            --username ${_AIRFLOW_WWW_USER_USERNAME:-admin} \
            --firstname Nirnaya \
            --lastname Admin \
            --role Admin \
            --email nirnaya@example.com \
            --password ${_AIRFLOW_WWW_USER_PASSWORD:-admin}
    fi
}

# Function to start Airflow
start_airflow() {
    print_colored "🌪️  Starting Airflow services..." $BLUE
    
    # Setup Airflow first
    setup_airflow
    
    # Find available port for Airflow
    AIRFLOW_PORT=$(find_available_port $AIRFLOW_PORT)
    print_colored "🌪️  Airflow will start on port: $AIRFLOW_PORT" $GREEN

    # Start Airflow scheduler in background
    print_colored "📅 Starting Airflow scheduler..." $YELLOW
    airflow scheduler &
    AIRFLOW_SCHEDULER_PID=$!

    # Wait a moment for scheduler to start
    sleep 3

    # Check Airflow version and use appropriate command
    AIRFLOW_VERSION=$(airflow version 2>/dev/null | head -n1 | cut -d' ' -f2 2>/dev/null || echo "unknown")

    if [[ "$AIRFLOW_VERSION" == "unknown" ]] || [[ $(echo "$AIRFLOW_VERSION" | cut -d'.' -f1) -ge 3 ]]; then
        # For Airflow 3.x and newer - use standalone
        print_colored "🌐 Starting Airflow standalone server..." $YELLOW
        airflow standalone &
        AIRFLOW_STANDALONE_PID=$!
        print_colored "✅ Airflow standalone started (PID: $AIRFLOW_STANDALONE_PID)" $GREEN
    else
        # For older versions - try webserver, fallback to standalone
        print_colored "🌐 Starting Airflow webserver..." $YELLOW
        if airflow webserver --port $AIRFLOW_PORT --daemon 2>/dev/null; then
            AIRFLOW_WEBSERVER_PID=$(pgrep -f "airflow-webserver")
            print_colored "✅ Airflow webserver started (PID: $AIRFLOW_WEBSERVER_PID)" $GREEN
        else
            print_colored "⚠️  Webserver command not available, using standalone..." $YELLOW
            airflow standalone &
            AIRFLOW_STANDALONE_PID=$!
            print_colored "✅ Airflow standalone started (PID: $AIRFLOW_STANDALONE_PID)" $GREEN
        fi
    fi

    print_colored "✅ Airflow services started" $GREEN
    print_colored "   📅 Scheduler (PID: $AIRFLOW_SCHEDULER_PID)" $GREEN
    print_colored "🌐 Airflow URL: http://localhost:$AIRFLOW_PORT" $BLUE
    print_colored "👤 Username: ${_AIRFLOW_WWW_USER_USERNAME:-admin}" $BLUE
    print_colored "🔑 Password: ${_AIRFLOW_WWW_USER_PASSWORD:-admin}" $BLUE
}

# Function to cleanup processes
cleanup() {
    print_colored "\n🛑 Shutting down services..." $YELLOW
    
    if [ ! -z "$FASTAPI_PID" ]; then
        kill $FASTAPI_PID 2>/dev/null
        print_colored "⚡ FastAPI server stopped" $YELLOW
    fi
    
    if [ ! -z "$MLFLOW_PID" ]; then
        kill $MLFLOW_PID 2>/dev/null
        print_colored "🔍 MLflow UI stopped" $YELLOW
    fi
    
    if [ ! -z "$AIRFLOW_WEBSERVER_PID" ]; then
        kill $AIRFLOW_WEBSERVER_PID 2>/dev/null
        print_colored "🌐 Airflow webserver stopped" $YELLOW
    fi
    
    if [ ! -z "$AIRFLOW_STANDALONE_PID" ]; then
        kill $AIRFLOW_STANDALONE_PID 2>/dev/null
        print_colored "🌐 Airflow standalone stopped" $YELLOW
    fi
    
    if [ ! -z "$AIRFLOW_SCHEDULER_PID" ]; then
        kill $AIRFLOW_SCHEDULER_PID 2>/dev/null
        print_colored "📅 Airflow scheduler stopped" $YELLOW
    fi
    
    # Kill any remaining processes
    pkill -f "airflow" 2>/dev/null
    pkill -f "uvicorn" 2>/dev/null
    
    print_colored "👋 All services stopped. Goodbye!" $GREEN
    exit 0
}

# Function to show help
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --fastapi-only    Start only FastAPI server"
    echo "  --mlflow-only     Start only MLflow UI"
    echo "  --airflow-only    Start only Airflow services" 
    echo "  --api-ml          Start FastAPI + MLflow"
    echo "  --api-airflow     Start FastAPI + Airflow"
    echo "  --ml-airflow      Start MLflow + Airflow"
    echo "  --fastapi-port    Set FastAPI port (default: 8000)"
    echo "  --mlflow-port     Set MLflow port (default: 5000)"
    echo "  --airflow-port    Set Airflow port (default: 8080)"
    echo "  --help, -h        Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                        # Start all services (FastAPI + MLflow + Airflow)"
    echo "  $0 --fastapi-only         # Start only FastAPI"
    echo "  $0 --mlflow-only          # Start only MLflow"
    echo "  $0 --airflow-only         # Start only Airflow"
    echo "  $0 --api-ml               # Start FastAPI + MLflow"
    echo "  $0 --api-airflow          # Start FastAPI + Airflow"
    echo "  $0 --ml-airflow           # Start MLflow + Airflow"
    echo "  $0 --fastapi-port 8001    # Use custom FastAPI port"
    echo "  $0 --mlflow-port 5001     # Use custom MLflow port"
    echo "  $0 --airflow-port 8081    # Use custom Airflow port"
}

# Parse command line arguments
FASTAPI_ONLY=false
MLFLOW_ONLY=false
AIRFLOW_ONLY=false
API_ML=false
API_AIRFLOW=false
ML_AIRFLOW=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --fastapi-only)
            FASTAPI_ONLY=true
            shift
            ;;
        --mlflow-only)
            MLFLOW_ONLY=true
            shift
            ;;
        --airflow-only)
            AIRFLOW_ONLY=true
            shift
            ;;
        --api-ml)
            API_ML=true
            shift
            ;;
        --api-airflow)
            API_AIRFLOW=true
            shift
            ;;
        --ml-airflow)
            ML_AIRFLOW=true
            shift
            ;;
        --fastapi-port)
            FASTAPI_PORT="$2"
            shift 2
            ;;
        --mlflow-port)
            MLFLOW_PORT="$2"
            shift 2
            ;;
        --airflow-port)
            AIRFLOW_PORT="$2"
            shift 2
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            print_colored "❌ Unknown option: $1" $RED
            show_help
            exit 1
            ;;
    esac
done

# Main execution
print_banner

# Trap Ctrl+C to cleanup
trap cleanup SIGINT SIGTERM

# Activate virtual environment
activate_venv

# Create logs directory if it doesn't exist
mkdir -p logs

# Start services based on options
if [ "$FASTAPI_ONLY" = true ]; then
    start_fastapi
    print_colored "\n⏳ FastAPI server is running. Press Ctrl+C to stop." $PURPLE
    wait $FASTAPI_PID
elif [ "$MLFLOW_ONLY" = true ]; then
    start_mlflow
    print_colored "\n⏳ MLflow UI is running. Press Ctrl+C to stop." $BLUE
    wait $MLFLOW_PID
elif [ "$AIRFLOW_ONLY" = true ]; then
    start_airflow
    print_colored "\n⏳ Airflow services are running. Press Ctrl+C to stop." $BLUE
    wait
elif [ "$API_ML" = true ]; then
    start_fastapi
    sleep 2
    start_mlflow
    echo ""
    print_colored "🎉 FastAPI + MLflow are running!" $GREEN
    echo "=================================================================="
    print_colored "⚡ FastAPI:      http://localhost:$FASTAPI_PORT" $PURPLE
    print_colored "📚 API Docs:     http://localhost:$FASTAPI_PORT/docs" $PURPLE
    print_colored "📊 MLflow UI:    http://localhost:$MLFLOW_PORT" $BLUE
    echo "=================================================================="
    print_colored "⏳ Services are running. Press Ctrl+C to stop both." $YELLOW
    wait
elif [ "$API_AIRFLOW" = true ]; then
    start_fastapi
    sleep 2
    start_airflow
    echo ""
    print_colored "🎉 FastAPI + Airflow are running!" $GREEN
    echo "=================================================================="
    print_colored "⚡ FastAPI:      http://localhost:$FASTAPI_PORT" $PURPLE
    print_colored "📚 API Docs:     http://localhost:$FASTAPI_PORT/docs" $PURPLE
    print_colored "🌪️  Airflow UI:   http://localhost:$AIRFLOW_PORT" $BLUE
    print_colored "👤 Airflow Login: ${_AIRFLOW_WWW_USER_USERNAME:-admin} / ${_AIRFLOW_WWW_USER_PASSWORD:-admin}" $BLUE
    echo "=================================================================="
    print_colored "⏳ Services are running. Press Ctrl+C to stop both." $YELLOW
    wait
elif [ "$ML_AIRFLOW" = true ]; then
    start_mlflow
    sleep 2
    start_airflow
    echo ""
    print_colored "🎉 MLflow + Airflow are running!" $GREEN
    echo "=================================================================="
    print_colored "📊 MLflow UI:    http://localhost:$MLFLOW_PORT" $BLUE
    print_colored "🌪️  Airflow UI:   http://localhost:$AIRFLOW_PORT" $BLUE
    print_colored "👤 Airflow Login: ${_AIRFLOW_WWW_USER_USERNAME:-admin} / ${_AIRFLOW_WWW_USER_PASSWORD:-admin}" $BLUE
    echo "=================================================================="
    print_colored "⏳ Services are running. Press Ctrl+C to stop both." $YELLOW
    wait
else
    # Start all three services
    start_fastapi
    sleep 2
    start_mlflow
    sleep 2
    start_airflow
    
    echo ""
    print_colored "🎉 All services are running!" $GREEN
    echo "=================================================================="
    print_colored "⚡ FastAPI:      http://localhost:$FASTAPI_PORT" $PURPLE
    print_colored "📚 API Docs:     http://localhost:$FASTAPI_PORT/docs" $PURPLE
    print_colored "📊 MLflow UI:    http://localhost:$MLFLOW_PORT" $BLUE
    print_colored "🌪️  Airflow UI:   http://localhost:$AIRFLOW_PORT" $BLUE
    print_colored "👤 Airflow Login: ${_AIRFLOW_WWW_USER_USERNAME:-admin} / ${_AIRFLOW_WWW_USER_PASSWORD:-admin}" $BLUE
    echo "=================================================================="
    print_colored "⏳ All services are running. Press Ctrl+C to stop all." $YELLOW
    
    # Wait for all processes
    wait
fi