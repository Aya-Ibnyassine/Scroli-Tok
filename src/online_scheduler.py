"""
ScroliTok - Online Scheduler

Déclenche le pipeline Online toutes les 5 minutes.
Un verrou désigne un seul processus responsable du scheduler.
Un second verrou empêche les entraînements concurrents.
"""

import logging
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler
from filelock import FileLock, Timeout

from src.online_pipeline import (
    ROOT,
    build_snapshot,
    check_retrain_needed,
    database_path,
    train_and_publish,
)

logger = logging.getLogger(__name__)

LOCK_DIR = ROOT / "artifacts" / "locks"
LEADER_LOCK_PATH = LOCK_DIR / "online_scheduler_leader.lock"
TRAINING_LOCK_PATH = LOCK_DIR / "online_training.lock"

INTERVAL_MINUTES = 5


def run_online_pipeline():
    """
    Exécute une seule fois le pipeline complet si de nouvelles données existent.

    Le verrou est interprocessus : il protège aussi contre
    un lancement manuel simultané ou un autre processus.
    """
    LOCK_DIR.mkdir(parents=True, exist_ok=True)

    training_lock = FileLock(str(TRAINING_LOCK_PATH))

    try:
        with training_lock.acquire(timeout=0):
            logger.info("Vérification du pipeline Online")

            snapshot = build_snapshot(database_path())

            decision = check_retrain_needed(snapshot)
            if not decision["should_retrain"]:
                logger.info("Réentraînement ignoré : %s", decision["reason"])
                return {"status": "skipped", **decision}

            result = train_and_publish(snapshot)

            status = result.get("status", "unknown")
            logger.info("Résultat du pipeline Online : %s", status)

            if status == "published":
                logger.info(
                    "Nouvelle génération publiée : %s",
                    result.get("generation_id"),
                )
            elif status == "insufficient_data":
                logger.warning(
                    "Entraînement ignoré : données insuffisantes. Raisons : %s",
                    result.get("reasons", []),
                )

            return result

    except Timeout:
        logger.info(
            "Un autre processus exécute déjà le pipeline. "
            "Cette exécution est ignorée."
        )
        return {"status": "skipped", "reason": "training_locked"}

    except Exception:
        logger.exception("Erreur pendant le pipeline Online")
        return {"status": "error"}


def start_online_scheduler():
    """
    Démarre le scheduler si ce processus obtient le verrou leader.

    Retourne un état permettant à FastAPI de l'arrêter proprement.
    """
    LOCK_DIR.mkdir(parents=True, exist_ok=True)

    leader_lock = FileLock(str(LEADER_LOCK_PATH))

    try:
        leader_lock.acquire(timeout=0)
    except Timeout:
        logger.info(
            "Un autre processus FastAPI possède déjà le scheduler."
        )
        return {
            "is_leader": False,
            "scheduler": None,
            "leader_lock": None,
        }

    scheduler = BackgroundScheduler(timezone="UTC")

    scheduler.add_job(
        run_online_pipeline,
        trigger="interval",
        minutes=INTERVAL_MINUTES,
        id="scrolitok_online_training",
        name="ScroliTok Online Training",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=60,
        next_run_time=datetime.now(timezone.utc),
        replace_existing=True,
    )

    try:
        scheduler.start()
        logger.info(
            "Scheduler Online démarré : intervalle de %s minutes",
            INTERVAL_MINUTES,
        )

        return {
            "is_leader": True,
            "scheduler": scheduler,
            "leader_lock": leader_lock,
        }

    except Exception:
        leader_lock.release()
        raise


def stop_online_scheduler(state):
    """Arrête le scheduler et libère le verrou leader."""
    if not state or not state.get("is_leader"):
        return

    scheduler = state.get("scheduler")
    leader_lock = state.get("leader_lock")

    try:
        if scheduler and scheduler.running:
            scheduler.shutdown(wait=False)
            logger.info("Scheduler Online arrêté.")
    finally:
        if leader_lock and leader_lock.is_locked:
            leader_lock.release()
            logger.info("Verrou leader libéré.")