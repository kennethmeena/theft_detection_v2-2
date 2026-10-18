#!/usr/bin/env python3
"""
Setup Verification Script
==========================
Checks that all dependencies are properly installed and configured.

"""

import sys
import subprocess
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f" {text}")
    print("="*70)


def check_python_version():
    """Check Python version >= 3.8."""
    print("\n[1/7] Checking Python version...")
    version = sys.version_info
    print(f"  Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("  ❌ ERROR: Python 3.8+ required")
        return False
    else:
        print("  ✓ Python version OK")
        return True


def check_package(package_name, import_name=None):
    """Check if a Python package is installed."""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"  ✓ {package_name}")
        return True
    except ImportError:
        print(f"  ❌ {package_name} not found")
        return False


def check_python_packages():
    """Check required Python packages."""
    print("\n[2/7] Checking Python packages...")
    
    packages = [
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('ultralytics', 'ultralytics'),
        ('opencv-python', 'cv2'),
        ('shapely', 'shapely'),
        ('scipy', 'scipy'),
        ('numpy', 'numpy'),
        ('pyyaml', 'yaml'),
        ('scikit-learn', 'sklearn'),
        ('psutil', 'psutil'),
    ]
    
    all_ok = True
    for package, import_name in packages:
        if not check_package(package, import_name):
            all_ok = False
    
    # Optional packages
    print("\n  Optional packages:")
    check_package('pyswip', 'pyswip')
    
    return all_ok


def check_torch_backends():
    """Check available PyTorch compute backends."""
    print("\n[3/7] Checking PyTorch compute backends...")
    
    try:
        import torch
        
        # Check MPS (Apple Silicon)
        if torch.backends.mps.is_available():
            print("  ✓ MPS (Apple Silicon) available")
            print("    → Optimized for M1/M2/M3 chips")
        else:
            print("  ⚠ MPS not available")
        
        # Check CUDA
        if torch.cuda.is_available():
            print("  ✓ CUDA available")
            print(f"    → GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("  ⚠ CUDA not available")
        
        # CPU is always available
        print("  ✓ CPU available (fallback)")
        
        return True
    
    except ImportError:
        print("  ❌ PyTorch not installed")
        return False


def check_swi_prolog():
    """Check if SWI-Prolog is installed."""
    print("\n[4/7] Checking SWI-Prolog installation...")
    
    try:
        result = subprocess.run(['swipl', '--version'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        
        if result.returncode == 0:
            version = result.stdout.split('\n')[0]
            print(f"  ✓ SWI-Prolog installed: {version}")
            try:
                from pyswip import Prolog
                p = Prolog()
                p.consult('surveillance_rules.pl')
                print("  ✓ PySwip loads surveillance_rules.pl (Prolog backend usable)")
            except Exception as e:
                print(f"  ❌ PySwip cannot load the rules: {e}")
                print("     Make sure `swipl` is on your PATH and pyswip>=0.3 is installed")
                print("     (pip install -U pyswip); it locates libswipl through swipl itself.")
                return False
            return True
        else:
            print("  ❌ SWI-Prolog not found")
            return False
    
    except FileNotFoundError:
        print("  ❌ SWI-Prolog not found in PATH")
        print("     Install instructions:")
        print("     - macOS: brew install swi-prolog")
        print("     - Windows: https://www.swi-prolog.org/download/stable")
        print("     - Linux: sudo apt-get install swi-prolog")
        return False
    
    except subprocess.TimeoutExpired:
        print("  ⚠ SWI-Prolog check timed out")
        return False


def check_project_files():
    """Check that all project files exist."""
    print("\n[5/7] Checking project files...")
    
    required_files = [
        'gluecode.py',
        'pipeline.py',
        'pruning.py',
        'scene_graph.py',
        'rule_weights.py',
        'evaluation.py',
        'surveillance_rules.pl',
        'config.yaml',
        'requirements.txt',
        'experiments/run_reasoning.py',
        'data/Temporal_Anomaly_Annotation_for_Testing_Videos.txt',
    ]
    
    all_ok = True
    for filename in required_files:
        if Path(filename).exists():
            print(f"  ✓ {filename}")
        else:
            print(f"  ❌ {filename} missing")
            all_ok = False
    
    return all_ok


def check_yolo_model():
    """Check if YOLO model exists."""
    print("\n[6/7] Checking YOLO model...")
    
    model_path = Path('yolo11m.pt')
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"  ✓ yolo11m.pt found ({size_mb:.1f} MB)")
        return True
    else:
        print("  ⚠ yolo11m.pt not found")
        print("     It will be downloaded automatically on first run")
        print("     Or download manually from:")
        print("     https://github.com/ultralytics/assets/releases/")
        return True  # Not critical, will auto-download


def test_import_modules():
    """Test importing custom modules."""
    print("\n[7/7] Testing custom module imports...")
    
    modules = [
        'pruning',
        'scene_graph',
        'pipeline',
        'evaluation'
    ]
    
    all_ok = True
    for module in modules:
        try:
            __import__(module)
            print(f"  ✓ {module}.py imports successfully")
        except Exception as e:
            print(f"  ❌ {module}.py import failed: {e}")
            all_ok = False
    
    return all_ok


def provide_recommendations(results):
    """Provide setup recommendations based on check results."""
    print_header("RECOMMENDATIONS")
    
    if not all(results.values()):
        print("\n⚠️  Some checks failed. Here's what to do:\n")
        
        if not results['python_version']:
            print("1. Upgrade Python to 3.8 or higher")
            print("   Download from: https://www.python.org/downloads/")
        
        if not results['packages']:
            print("2. Install missing Python packages:")
            print("   pip install -r requirements.txt")
        
        if not results['swi_prolog']:
            print("3. Install SWI-Prolog:")
            print("   - macOS: brew install swi-prolog")
            print("   - Windows: https://www.swi-prolog.org/download/stable")
            print("   - Linux: sudo apt-get install swi-prolog")
            print("   (System will work without it using mock reasoning)")
        
        if not results['files']:
            print("4. Ensure all project files are in the current directory")
        
        if not results['modules']:
            print("5. Fix module import errors (check syntax in .py files)")
    
    else:
        print("\n✅ All checks passed! System is ready to use.\n")
        print("Next steps:")
        print("1. Run the tests: python -m pytest -q tests/")
        print("2. Try a video: python gluecode.py --video path/to/clip.mp4")
        print("3. Experiments: see EXPERIMENTS.md")


def main():
    """Run all setup checks."""
    print_header("Neuro-Symbolic Theft Detection - Setup Checker")
    print("\nThis script verifies that your system is ready to run.")
    
    results = {
        'python_version': check_python_version(),
        'packages': check_python_packages(),
        'backends': check_torch_backends(),
        'swi_prolog': check_swi_prolog(),
        'files': check_project_files(),
        'yolo_model': check_yolo_model(),
        'modules': test_import_modules()
    }
    
    # Summary
    print_header("SETUP CHECK SUMMARY")
    
    passed = sum(results.values())
    total = len(results)
    
    print(f"\nPassed: {passed}/{total} checks")
    
    for check, result in results.items():
        status = "✓" if result else "❌"
        print(f"  {status} {check.replace('_', ' ').title()}")
    
    provide_recommendations(results)
    
    print("\n" + "="*70)
    
    # Return exit code
    return 0 if all(results.values()) else 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
