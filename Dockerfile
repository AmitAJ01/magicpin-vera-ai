FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py conversation_handlers.py ./
COPY vera/ ./vera/

EXPOSE 8080

CMD ["python", "bot.py"]
