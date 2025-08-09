from main_pipeline import JobClassificationPipeline
import argparse
import sys
import os

def print_banner():
    """Print application banner"""
    print("=" * 60)
    print("🤖 JOB CLASSIFICATION ML PIPELINE")
    print("=" * 60)

def print_prediction_result(result):
    """Format and print prediction results"""
    print("\n" + "=" * 40)
    print("📊 PREDICTION RESULTS")
    print("=" * 40)
    
    if isinstance(result, dict) and 'error' in result:
        print(f"❌ Error: {result['error']}")
        return
    
    if isinstance(result, dict):
        print(f"🎯 Predicted Category: {result.get('predicted_category', 'Unknown')}")
        print(f"🔍 Confidence: {result.get('confidence', 0):.2%}")
        
        top_predictions = result.get('top_predictions', [])
        if top_predictions and len(top_predictions) > 1:
            print(f"\n📈 Top 3 Predictions:")
            print("-" * 30)
            for i, pred in enumerate(top_predictions[:3], 1):
                category = pred.get('category', 'Unknown')
                probability = pred.get('probability', 0)
                print(f"{i}. {category:<25} {probability:.2%}")
    else:
        print(f"🎯 Predicted Category: {result}")

def main():
    print_banner()
    
    parser = argparse.ArgumentParser(
        description='Job Classification ML Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --analyze                          # Analyze dataset
  python main.py --train                           # Train model (fast)
  python main.py --train --train-all               # Train all models (slower)
  python main.py --predict "Software Developer"    # Predict job category
  python main.py --data-path /path/to/data.csv     # Use custom data path
        """
    )
    
    # Data options
    parser.add_argument('--data-path', type=str, 
                       help='Path to the dataset (CSV file)')
    
    # Training options
    parser.add_argument('--train', action='store_true',
                       help='Train the model')
    parser.add_argument('--train-all', action='store_true',
                       help='Train all models for comparison (slower)')
    
    # Analysis options
    parser.add_argument('--analyze', action='store_true',
                       help='Analyze the dataset without training')
    
    # Prediction options
    parser.add_argument('--predict', type=str,
                       help='Job description to classify')
    
    # API options
    parser.add_argument('--api', action='store_true',
                       help='Start the API server')
    
    args = parser.parse_args()
    
    # Check if no arguments provided
    if len(sys.argv) == 1:
        parser.print_help()
        return
    
    try:
        print("🚀 Initializing pipeline...")
        pipeline = JobClassificationPipeline()
        print("✅ Pipeline initialized successfully!\n")
        
        # Dataset analysis mode
        if args.analyze:
            print("📊 Starting dataset analysis...")
            pipeline.analyze_dataset(args.data_path)
            print("\n✅ Dataset analysis completed!")
            
        # Training mode
        elif args.train or args.train_all:
            print("🏋️ Starting model training...")
            
            if args.train_all:
                print("⚠️  Training all models - this may take a while...")
            else:
                print("🏃 Training logistic regression model (fast mode)...")
            
            model = pipeline.run_pipeline(
                data_path=args.data_path,
                train_all_models=args.train_all
            )
            
            print("\n" + "=" * 50)
            print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
            print("=" * 50)
            print("✅ Model trained and saved")
            print("✅ Preprocessors saved")
            print("✅ Ready for predictions")
            print("\n💡 Usage examples:")
            print("   python main.py --predict 'Software Developer with Python experience'")
            print("   python main.py --api  # Start API server")
            
        # Prediction mode
        elif args.predict:
            print(f"🔮 Predicting job category for: '{args.predict[:50]}...'")
            result = pipeline.predict_Job_Ttl(args.predict)
            print_prediction_result(result)
            
        # API mode
        elif args.api:
            print("🌐 Starting API server...")
            print("📡 API will be available at: http://localhost:8000")
            print("📖 API documentation: http://localhost:8000/docs")
            print("⚠️  Press Ctrl+C to stop the server")
            
            try:
                import uvicorn
                uvicorn.run(
                    "api:app",
                    host="0.0.0.0",
                    port=8000,
                    reload=True,
                    log_level="info"
                )
            except ImportError:
                print("❌ uvicorn not installed. Install with: pip install uvicorn")
                sys.exit(1)
        
        else:
            print("❌ No valid action specified. Use --help for options.")
            parser.print_help()
            
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("💡 Make sure all required modules are installed:")
        print("   pip install -r requirements.txt")
        sys.exit(1)
        
    except FileNotFoundError as e:
        print(f"❌ File Not Found: {e}")
        print("💡 Check if the data file path is correct")
        print("💡 Make sure the model is trained before making predictions")
        sys.exit(1)
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        print(f"🔍 Error type: {type(e).__name__}")
        
        # Show detailed traceback in debug mode
        if os.getenv('DEBUG', '').lower() in ('1', 'true', 'yes'):
            import traceback
            print("\n🐛 DEBUG TRACEBACK:")
            traceback.print_exc()
        else:
            print("💡 Set DEBUG=1 environment variable for detailed error trace")
            
        sys.exit(1)

if __name__ == "__main__":
    main()