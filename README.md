# career-ml
Being used to learn the general concepts and deepen understanding of ML

# Setup

- Ensure that python 3.11 is installed on your machine. You can check this by running the following command in your terminal:

```bash
    python3 --version
```

if you do not have python 3.11 installed, you can download it from the official python website: [Python 3.11](https://www.python.org/downloads/release/python-3110/)

- Install uv

```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh # Install using curl
    brew install uv # Install using brew
```

- Install the dependencies

```bash
    uv sync # This will install the dependencies that is found inside of pyproject.toml
```

## Docker Setup

- Build the docker image using the dockerfile
```bash
    docker build -t ml-setup .
```
Run the docker container
```bash
    docker run ml-setup
```

# Installation Checklist
## Local
- [ ] Python installed.
- [ ] uv installed.
- [ ] Run uv sync to install the project dependencies.
- [ ] Verify that panadas and scikit-learn is both installed.
- [ ] Test run the python file [hello.py](/src/hello.py). It will verify that panadas is installed correctly.

## Docker
- [ ] Docker Engine installed.
- [ ] Build the Docker file using the command above.
- [ ] Verify that the [hello.py](/src/hello.py) has run. 
