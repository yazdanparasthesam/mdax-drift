.PHONY: install fetch news features train simulate explain walkforward predict run_all dashboard test clean docker-build docker-ui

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

dashboard:
	streamlit run dashboard/app.py

test:
	pytest tests/ -q

report:
	python main.py report

docker-build:
	docker build -t mdax-drift .

docker-ui:
	docker run --rm -p 8501:8501 mdax-drift streamlit run dashboard/app.py --server.port=8501 --server.address=0.0.0.0

clean:
	rm -rf data/processed/* models/*.joblib reports/*.csv reports/*.json reports/*.png
