FROM python:3.12-slim

WORKDIR /src

ADD src/hello.py /src
ADD pyproject.toml .

RUN pip install --no-cache-dir .

CMD ["python", "hello.py"]