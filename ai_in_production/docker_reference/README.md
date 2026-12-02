
# Build the image
docker build -t ml-api:latest .

# Run a container
docker run -p 8000:8000 ml-api:latest

# Run with a GPU
docker run --gpus all -p 8000:8000 ml-api:latest

# Run in background
docker run -d -p 8000:8000 --name my-api ml-api:latest

# View logs
docker logs my-api

# Stop
docker stop my-api

#Managing multiple services - docker compose.yml

# Start all services
docker compose up -d

# Scale the API horizontally
docker compose up -d --scale api=3

# View all running containers
docker compose ps

# Stop everything
docker compose down
