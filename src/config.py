from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    gemini_api_key: str
    embedding_model: str
    frame_interval_sec: float
    top_k: int
    embed_concurrency: int
    embed_max_retries: int
    embed_backoff_sec: float
    enable_persistence: bool
    persistence_dir: str
    vector_backend: str
    qdrant_url: str
    qdrant_api_key: str
    min_similarity: float
    frame_strategy: str
    scene_threshold: float
    max_visual_frames: int
    enable_query_expansion: bool
    rrf_k: int
    transcript_weight: float
    visual_weight: float
    demo_mode: bool
    max_videos_per_session: int
    max_upload_mb: int
    shared_library: bool

    @classmethod
    def from_env(cls) -> 'AppConfig':
        load_dotenv()
        demo_mode = os.getenv('VIDEOSENSE_DEMO_MODE', 'false').strip().lower() in {'1', 'true', 'yes'}

        return cls(
            gemini_api_key=os.getenv('GEMINI_API_KEY', '').strip(),
            embedding_model=os.getenv('VIDEOSENSE_EMBEDDING_MODEL', 'gemini-embedding-2-preview').strip(),
            frame_interval_sec=float(os.getenv('VIDEOSENSE_FRAME_INTERVAL_SEC', '2.0')),
            top_k=int(os.getenv('VIDEOSENSE_TOP_K', '3')),
            embed_concurrency=int(os.getenv('VIDEOSENSE_EMBED_CONCURRENCY', '4')),
            embed_max_retries=int(os.getenv('VIDEOSENSE_EMBED_MAX_RETRIES', '2')),
            embed_backoff_sec=float(os.getenv('VIDEOSENSE_EMBED_BACKOFF_SEC', '1.0')),
            enable_persistence=os.getenv('VIDEOSENSE_ENABLE_PERSISTENCE', 'false').strip().lower() in {'1', 'true', 'yes'},
            persistence_dir=os.getenv('VIDEOSENSE_PERSISTENCE_DIR', '.videosense/chroma').strip(),
            vector_backend=os.getenv('VIDEOSENSE_VECTOR_BACKEND', 'auto').strip(),
            qdrant_url=os.getenv('VIDEOSENSE_QDRANT_URL', '').strip(),
            qdrant_api_key=os.getenv('VIDEOSENSE_QDRANT_API_KEY', '').strip(),
            min_similarity=float(os.getenv('VIDEOSENSE_MIN_SIMILARITY', '0.3')),
            frame_strategy=os.getenv('VIDEOSENSE_FRAME_STRATEGY', 'scene').strip(),
            scene_threshold=float(os.getenv('VIDEOSENSE_SCENE_THRESHOLD', '27.0')),
            max_visual_frames=int(os.getenv('VIDEOSENSE_MAX_VISUAL_FRAMES', '300')),
            enable_query_expansion=os.getenv('VIDEOSENSE_ENABLE_QUERY_EXPANSION', 'true').strip().lower() in {'1', 'true', 'yes'},
            rrf_k=int(os.getenv('VIDEOSENSE_RRF_K', '60')),
            transcript_weight=float(os.getenv('VIDEOSENSE_TRANSCRIPT_WEIGHT', '1.15')),
            visual_weight=float(os.getenv('VIDEOSENSE_VISUAL_WEIGHT', '1.0')),
            # Public demo guards. Indexing is memory-heavy and the hosted demo runs
            # on a shared 1 GB container, so one large upload can evict everyone.
            # These cap the blast radius; they are off for a local run.
            demo_mode=demo_mode,
            max_videos_per_session=int(os.getenv('VIDEOSENSE_MAX_VIDEOS_PER_SESSION', '3')),
            max_upload_mb=int(os.getenv('VIDEOSENSE_MAX_UPLOAD_MB', '200')),
            # One library for everyone who opens the app. Off unless asked for, because
            # on a public server it shows each visitor the videos of all the others.
            shared_library=not demo_mode
            and os.getenv('VIDEOSENSE_SHARED_LIBRARY', 'false').strip().lower() in {'1', 'true', 'yes'},
        )
