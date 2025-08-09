#!/usr/bin/env python3
"""
Script to fix import statements in all Python files
Run this from the innermost job_classification_pipeline directory
"""

import os
import re
import glob

def fix_imports_in_file(file_path):
    """Fix import statements in a single Python file"""
    
    print(f"Processing: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    original_content = content
    
    # Common import patterns to fix
    import_patterns = [
        # Fix: from config import config
        (r'from job_classification_pipeline\.config import', 'from config import'),
        
        # Fix: from ingestion import DataIngestion
        (r'from job_classification_pipeline\.ingestion import', 'from ingestion import'),
        
        # Fix: from preprocessing import DataPreprocessing
        (r'from job_classification_pipeline\.preprocessing import', 'from preprocessing import'),
        
        # Fix: from training import ModelTraining
        (r'from job_classification_pipeline\.training import', 'from training import'),
        
        # Fix: from evaluation import ModelEvaluation
        (r'from job_classification_pipeline\.evaluation import', 'from evaluation import'),
        
        # Fix: from prediction import ModelPrediction
        (r'from job_classification_pipeline\.prediction import', 'from prediction import'),
        
        # Fix: from main_pipeline import JobClassificationPipeline
        (r'from job_classification_pipeline\.main_pipeline import', 'from main_pipeline import'),
        
        # Fix: import job_classification_pipeline.config.config as config
        (r'import job_classification_pipeline\.config\.config as', 'import config.config as'),
        
        # Fix any other job_classification_pipeline.module patterns
        (r'from job_classification_pipeline\.([a-zA-Z_][a-zA-Z0-9_]*) import', r'from \1 import'),
        (r'import job_classification_pipeline\.([a-zA-Z_][a-zA-Z0-9_]*)', r'import \1'),
    ]
    
    # Apply all patterns
    for pattern, replacement in import_patterns:
        content = re.sub(pattern, replacement, content)
    
    # Write back if changed
    if content != original_content:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"  ✅ Fixed imports in {file_path}")
        return True
    else:
        print(f"  ℹ️  No changes needed in {file_path}")
        return False

def main():
    """Fix imports in all Python files in current directory"""
    
    print("🔧 Fixing import statements in Python files...")
    print("=" * 50)
    
    # Get all Python files in current directory
    python_files = glob.glob("*.py")
    
    if not python_files:
        print("❌ No Python files found in current directory")
        print("Make sure you're running this from the correct directory:")
        print("  cd /path/to/job_classification_pipeline/job_classification_pipeline/job_classification_pipeline/")
        return
    
    fixed_count = 0
    
    for file_path in python_files:
        if fix_imports_in_file(file_path):
            fixed_count += 1
    
    print("=" * 50)
    print(f"🎉 Processing complete!")
    print(f"📊 Files processed: {len(python_files)}")
    print(f"🔧 Files modified: {fixed_count}")
    
    if fixed_count > 0:
        print("\n💡 Now try running your main.py again:")
        print("  python main.py --help")
    else:
        print("\n💡 If you're still having issues, check:")
        print("  1. Directory structure")
        print("  2. Missing __init__.py files")
        print("  3. Virtual environment activation")

if __name__ == "__main__":
    main()