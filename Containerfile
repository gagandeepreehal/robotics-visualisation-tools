FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY . /app
WORKDIR /app
RUN pip install --no-cache-dir .
ENTRYPOINT ["python", "-m", "robotics_visualisation"]
CMD ["--output", "/tmp/demo.png"]
