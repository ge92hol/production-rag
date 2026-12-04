"""Load the sample corpus into the index (idempotent: re-running skips duplicates).

Run from rag_chain/:  python -m api.seed [--strategy recursive]
"""
import argparse
import logging

from api import service


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategy", choices=service.CHUNKING_STRATEGIES, default="recursive")
    parser.add_argument("--dir", default=str(service.SAMPLE_CORPUS_DIR))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    for item in service.seed_sample_corpus(args.strategy, args.dir):
        print(f"{item['source_document']}: {item['chunks_indexed']} indexed, "
              f"{item['duplicates_skipped']} duplicates skipped ({item['chunking_strategy']})")


if __name__ == "__main__":
    main()
