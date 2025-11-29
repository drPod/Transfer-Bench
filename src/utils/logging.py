"""Structured logging utilities for Transfer-Bench."""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime

from ..config import Config


def setup_logging(
    log_level: str = None,
    log_file: Optional[Path] = None,
    console: bool = True
) -> logging.Logger:
    """
    Set up structured logging for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional path to log file
        console: Whether to log to console
        
    Returns:
        Configured logger instance
    """
    if log_level is None:
        log_level = Config.LOG_LEVEL
    
    # Create logger
    logger = logging.getLogger("transfer_bench")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    else:
        # Default log file in project root
        log_dir = Config.PROJECT_ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        default_log_file = log_dir / f"transfer_bench_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(default_log_file)
        file_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = "transfer_bench") -> logging.Logger:
    """Get a logger instance."""
    return logging.getLogger(name)

