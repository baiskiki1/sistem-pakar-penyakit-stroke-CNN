# Gunakan image Python resmi
FROM python:3.9

# Tentukan direktori kerja
WORKDIR /code

# Salin file requirements dan instal library
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Salin semua file project (model, scaler, main.py)
COPY . .

# Jalankan aplikasi pada port 7860 (Port standar Hugging Face)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]