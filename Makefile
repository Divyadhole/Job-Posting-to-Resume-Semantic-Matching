PY ?= python

.PHONY: install corpus train pool judge eval test demo all

install:
	$(PY) -m pip install -r requirements.txt

corpus:   ## download LinkedIn postings, build eval corpus + disjoint training pool
	$(PY) scripts/build_corpus.py

train:    ## train two-tower projection heads (CPU, a few minutes)
	$(PY) scripts/train_two_tower.py

pool:     ## rank with every system, write the blind judging pool
	$(PY) scripts/build_pool.py

judge:    ## LLM-as-judge labels for the pool (needs Anthropic credentials)
	$(PY) scripts/run_judging.py

eval:     ## metrics + paired significance tests -> reports/
	$(PY) scripts/run_eval.py

test:
	$(PY) -m pytest -q tests

demo:
	$(PY) -m uvicorn app.main:app --reload --port 8000

all: corpus train pool judge eval
