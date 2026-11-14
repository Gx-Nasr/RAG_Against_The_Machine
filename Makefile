Q=what find_cuda_init function doing?


index:
	@uv run python3 -m src index --max_chunk_size 2000

search_dataset:
	uv run python3 -m src search_dataset --dataset_path="datasets_public/public/UnansweredQuestions/dataset_docs_public.json" --k=10 --save_directory="data/output/"



answer:
	uv run python3 -m src answer "$Q" --k=5

search:
	uv run python3 -m src search "$Q" --k=5

install:
	uv sync

answer_dataset:
	uv run python3 -m src answer_dataset --student_search_results_path="data/output/search_results/search_dataset.json" --save_directory="data/output"

clean:
	@rm -rf src/__pycache__
	@rm -rf src/hasher/__pycache__
	@rm -rf src/chunker/__pycache__

fclean:
	@rm -f data/hash/hash_files.json
	@rm -rf data/processed
	@rm -rf src/__pycache__
	@rm -rf src/hasher/__pycache__
	@rm -rf src/chunker/__pycache__
