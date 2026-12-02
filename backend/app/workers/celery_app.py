from celery import Celery

from app.core.config import settings

broker_transport_options: dict[str, object] = {
    "visibility_timeout": 4 * 3600,
}
if settings.CELERY_BROKER_KEY_PREFIX:
    broker_transport_options["global_keyprefix"] = settings.CELERY_BROKER_KEY_PREFIX

celery_app = Celery(
    "supportai",
    broker=settings.REDIS_URL,
    include=["app.workers.tasks", "app.workers.memory_tasks"],  # loaded by the worker only, never by the API and memory
)

celery_app.conf.update(
    timezone="UTC",
    task_acks_late=True,                  # confirm a job only after it finishes
    task_reject_on_worker_lost=True,      # a job whose worker died goes back to the queue
    worker_prefetch_multiplier=1,         # long jobs: take one at a time
    broker_connection_retry_on_startup=True,
    # Redis re-delivers unconfirmed jobs after this long. Our claim lock makes a duplicate harmless.
    broker_transport_options=broker_transport_options,
    beat_schedule={
        "recover-stuck-documents": {
            "task": "documents.recover_stuck",
            "schedule": 300.0,  # every 5 minutes
        }
    },
)
