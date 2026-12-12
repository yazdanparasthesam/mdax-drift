.PHONY: help install fetch news features train simulate explain walkforward predict run_all dashboard test report clean docker-build docker-run docker-daily docker-ui lint

help:
	@echo "Available targets:"
	@echo "  make install          install dependencies"
	@echo "  make fetch            download price/macro data (yf, FRED)"
	@echo "  make news             pull German disclosures / news"
	@echo "  make features         build unified dataset + features"
	@echo "  make train            train & tune all models"
	@echo "  make simulate         run all trading simulations"
	@echo "  make report           generate equity-curve plots"
	@echo "  make run_all          full pipeline (fetch+features+train+simulate+report)"
	@echo "  make explain          SHAP explainability"
	@echo "  make walkforward      walk-forward validation"
	@echo "  make predict          daily prediction"
	@echo "  make dashboard        launch Streamlit dashboard"
	@echo "  make docker-build     build Docker image"
	@echo "  make docker-run       run full pipeline in Docker"
	@echo "  make docker-daily     run daily prediction in Docker"
	@echo "  make docker-ui        run dashboard in Docker (port 8501)"
	@echo "  make test             run pytest"
	@echo "  make lint             ruff check"
	@echo "  make clean            remove generated outputs"

install:
	pip install --upgrade pip
	pip install -r requirements.txt

fetch:
	python main.py fetch

news:
	python main.py news

features:
	python main.py features

train:
	python main.py train

simulate:
	python main.py simulate
	python main.py report

explain:
	python main.py explain

walkforward:
	python main.py walkforward

predict:
	python main.py predict

run_all:
	python main.py run_all
	python main.py report

report:
	python main.py report

dashboard:
	streamlit run dashboard/app.py

test:
	pytest tests/ -q

lint:
	ruff check src/ scripts/ tests/ dashboard/

docker-build:
	docker build -t mdax-drift:latest -f docker/Dockerfile .

docker-run:
	docker run --rm \
		-v $(PWD)/data:/app/data \
		-v $(PWD)/storage:/app/storage \
		-v $(PWD)/models:/app/models \
		-v $(PWD)/reports:/app/reports \
		--env-file .env \
		mdax-drift:latest

docker-daily:
	docker run --rm \
		-v $(PWD)/data:/app/data \
		-v $(PWD)/storage:/app/storage \
		-v $(PWD)/models:/app/models \
		-v $(PWD)/reports:/app/reports \
		--env-file .env \
		mdax-drift:latest python main.py predict

docker-ui:
	docker run --rm -p 8501:8501 \
		-v $(PWD)/data:/app/data \
		-v $(PWD)/models:/app/models \
		-v $(PWD)/reports:/app/reports \
		mdax-drift:latest streamlit run dashboard/app.py --server.port=8501 --server.address=0.0.0.0

clean:
	rm -rf data/processed/* models/*.joblib reports/*.csv reports/*.json reports/*.png
