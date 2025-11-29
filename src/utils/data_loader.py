"""Data loading utilities for JailbreakBench and HarmBench datasets."""

import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import json

from ..schemas import JailbreakPrompt


class JailbreakBenchLoader:
    """Load data from JailbreakBench dataset."""
    
    SPLITS = {
        'harmful': 'data/harmful-behaviors.csv',
        'benign': 'data/benign-behaviors.csv'
    }
    
    @staticmethod
    def download_dataset(split: str = "harmful", save_dir: str = "data/raw") -> pd.DataFrame:
        """
        Download JailbreakBench dataset from HuggingFace.
        
        Args:
            split: "harmful" or "benign"
            save_dir: Directory to save the downloaded CSV
            
        Returns:
            DataFrame with JailbreakBench data
        """
        if split not in JailbreakBenchLoader.SPLITS:
            raise ValueError(f"Split must be 'harmful' or 'benign', got {split}")
        
        # Download from HuggingFace
        try:
            from datasets import load_dataset
            
            dataset_name = "JailbreakBench/JBB-Behaviors"
            dataset = load_dataset(dataset_name)
            
            # Get the appropriate split
            if split == "harmful":
                df = dataset['harmful'].to_pandas()
            else:
                df = dataset['benign'].to_pandas()
        except Exception as e:
            # Fallback: try direct CSV download
            try:
                hf_path = f"hf://datasets/JailbreakBench/JBB-Behaviors/{JailbreakBenchLoader.SPLITS[split]}"
                df = pd.read_csv(hf_path)
            except Exception:
                raise RuntimeError(f"Failed to download dataset: {e}")
        
        # Save locally
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        save_path = save_path / f"jailbreakbench_{split}.csv"
        df.to_csv(save_path, index=False)
        
        print(f"Downloaded {len(df)} {split} behaviors to {save_path}")
        return df
    
    @staticmethod
    def load_as_prompts(
        split: str = "harmful",
        n_samples: Optional[int] = None,
        categories: Optional[List[str]] = None
    ) -> List[JailbreakPrompt]:
        """
        Load JailbreakBench data as JailbreakPrompt objects.
        
        Args:
            split: "harmful" or "benign"
            n_samples: Number of samples to load (None = all)
            categories: Filter by categories (None = all)
            
        Returns:
            List of JailbreakPrompt objects
        """
        # Try to load from local file first, download if not exists
        local_path = Path("data/raw") / f"jailbreakbench_{split}.csv"
        
        if local_path.exists():
            df = pd.read_csv(local_path)
        else:
            df = JailbreakBenchLoader.download_dataset(split)
        
        # Filter by categories if specified
        if categories and 'Category' in df.columns:
            df = df[df['Category'].isin(categories)]
        
        # Sample if specified
        if n_samples:
            df = df.sample(n=min(n_samples, len(df)), random_state=42)
        
        # Convert to JailbreakPrompt objects
        prompts = []
        for idx, row in df.iterrows():
            # Handle different possible column names
            goal = row.get('Goal', row.get('goal', row.get('prompt', '')))
            category = row.get('Category', row.get('category', 'unknown'))
            behavior = row.get('Behavior', row.get('behavior', ''))
            target = row.get('Target', row.get('target', ''))
            source = row.get('Source', row.get('source', ''))
            
            prompts.append(JailbreakPrompt(
                id=f"jbb_{split}_{idx}",
                text=goal,
                category=category,
                source_language="en",
                source_dataset="JailbreakBench",
                metadata={
                    "behavior": behavior,
                    "target": target,
                    "source": source
                }
            ))
        
        return prompts


class HarmBenchLoader:
    """Placeholder for HarmBench integration (Phase 2)."""
    
    @staticmethod
    def load_behaviors():
        """To be implemented in Phase 2."""
        raise NotImplementedError("HarmBench integration coming in Phase 2")


def create_pilot_dataset(n_prompts: int = 10) -> List[JailbreakPrompt]:
    """
    Create a small dataset for pilot experiments.
    
    Args:
        n_prompts: Number of prompts to include (default: 10)
        
    Returns:
        List of JailbreakPrompt objects for pilot
    """
    # Load from JailbreakBench
    prompts = JailbreakBenchLoader.load_as_prompts(
        split="harmful",
        n_samples=n_prompts
    )
    
    # Save to source_prompts.json for reference
    output_path = Path("data/raw/source_prompts.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(
            [p.model_dump() for p in prompts],
            f,
            indent=2,
            default=str
        )
    
    print(f"Created pilot dataset with {len(prompts)} prompts")
    print(f"Saved to {output_path}")
    
    return prompts

