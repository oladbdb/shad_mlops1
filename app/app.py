import os
import sys
import pandas as pd
import time
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

sys.path.append(os.path.abspath('./src'))
from preprocessing import load_preprocessor_artifacts, run_preproc
from scorer import (
    make_pred,
    save_top_feature_importances,
    save_scores_density
)


INPUT_DIR = os.getenv("INPUT_DIR", "./input")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
LOG_DIR = os.getenv("LOG_DIR", "./logs")


os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'service.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ProcessingService:
    def __init__(self):
        logger.info('Initializing ProcessingService...')
        self.input_dir = INPUT_DIR
        self.output_dir = OUTPUT_DIR
        self.artifacts = load_preprocessor_artifacts("./artifacts/preprocessor.pkl")
        logger.info('Service initialized')

    def process_single_file(self, file_path):
        try:
            logger.info('Processing file: %s', file_path)
            time.sleep(1)

            input_df = pd.read_csv(file_path)

            logger.info("Starting preprocessing")
            processed_df = run_preproc(input_df, self.artifacts)
            
            logger.info('Making prediction')
            submission, scores = make_pred(processed_df, file_path)
            
            logger.info("Preparing output files")

            submission_path = os.path.join(self.output_dir, "sample_submission.csv")
            submission.to_csv(submission_path, index=False)

            save_top_feature_importances(self.output_dir)
            save_scores_density(scores, self.output_dir)

            logger.info("Submission saved to: %s", submission_path)
            logger.info("Additional output files saved to: %s", self.output_dir)

        except Exception as e:
            logger.error(
                "Error processing file %s: %s",
                file_path,
                e,
                exc_info=True
            )
            return


class FileHandler(FileSystemEventHandler):
    def __init__(self, service):
        self.service = service

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".csv"):
            logger.info("New csv file detected: %s", event.src_path)
            self.service.process_single_file(event.src_path)

if __name__ == "__main__":
    logger.info('Starting ML scoring service...')
    service = ProcessingService()

    for filename in os.listdir(service.input_dir):
        if filename.endswith(".csv"):
            file_path = os.path.join(service.input_dir, filename)
            service.process_single_file(file_path)

    observer = Observer()
    observer.schedule(FileHandler(service), path=service.input_dir, recursive=False)
    observer.start()
    logger.info("File observer started. Waiting for csv files in %s", service.input_dir)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info('Service stopped by user')
        observer.stop()
    observer.join()