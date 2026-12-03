Q ?= what does find_cuda_init function do?
K ?= 5

DATASET_PATH ?= datasets_public/public/UnansweredQuestions/dataset_docs_public.json
SEARCH_OUTPUT_RES_DIR ?= data/output/search_result
ANSWER_OUTPUT_RES_DIR ?= data/output/answer_result
SEARCH_RES_DIR ?= data/output/search_dataset/search_result/dataset_docs_public.json
GROUND_TRUTH_PATH ?= datasets_public/public/AnsweredQuestions/dataset_docs_public.json
METHOD ?= bm25


install:
	uv sync

run: index

index:
	@uv run python3 -m src index --max_chunk_size=1000
	echo "Indexing is running"

search:
	@uv run python3 -m src search "$(Q)" --k=$(K) --method=$(METHOD)
	echo "search is running"

search_dataset:
	@uv run python3 -m src search_dataset \
		--dataset_path=$(DATASET_PATH) \
		--k=$(K) \
		--save_directory=$(SEARCH_OUTPUT_RES_DIR) --method=$(METHOD)
	echo "search dataset is running..."

answer:
	@uv run python3 -m src answer "$(Q)" --k=$(K) --method=$(METHOD)
	echo "answer is running..."

answer_dataset:
	@uv run python3 -m src answer_dataset \
		--student_search_results_path=$(SEARCH_RES_DIR) \
		--save_directory=$(ANSWER_OUTPUT_RES_DIR)
	echo "answer dataset is running..."

evaluate:
	@uv run python3 -m src evaluate \
		--student_search_results_path=$(SEARCH_RES_DIR) \
		--dataset_path=$(GROUND_TRUTH_PATH) \
	echo "evaluate is running..."

clean:
	@rm -rf .mypy_cache
	@rm -rf src/__pycache__
	@rm -rf src/*/__pycache__
	@rm -rf src/*/*/__pycache__

lint:
	@uv run flake8 src && uv run mypy src --warn-return-any \
		--warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs 

.PHONY: install run index search search_dataset answer answer_dataset evaluate clean