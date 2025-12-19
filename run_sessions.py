"""
Master Session Controller - Run competition pipeline across multiple sessions
"""
import os
import sys
from session_manager import SessionManager, create_session_plan

def main():
    """Main session controller"""
    
    print("="*80)
    print("🏆 DERMOSCOPIC IMAGE CLASSIFICATION - COMPETITION PIPELINE")
    print("="*80)
    print("Multi-session training pipeline for 94% accuracy + 0.52 F1 + ONNX <50MB")
    
    # Initialize session manager
    manager = SessionManager()
    
    # Show current status
    print("\n📋 CURRENT PROGRESS:")
    status = manager.get_status()
    
    # Get recommendations
    recommendations = manager.recommend_next_session()
    
    if not recommendations:
        print("\n🎉 ALL SESSIONS COMPLETED!")
        print("🏆 Competition pipeline finished - ready for submission!")
        return
    
    # Show session plan
    print("\n📋 COMPLETE SESSION PLAN:")
    print("="*60)
    
    sessions = create_session_plan()
    completed_phases = [p['phase'] for p in status['completed_phases']]
    
    for i, session in enumerate(sessions, 1):
        phase_name = f"Phase {i}"
        status_icon = "✅" if phase_name in completed_phases else "⏳"
        
        print(f"\n{status_icon} {i}. {session['name']} ({session['duration']})")
        for step in session['steps']:
            print(f"     {step}")
        print(f"     → {session['checkpoint']}")
    
    # Show next recommendation
    print(f"\n🎯 RECOMMENDED NEXT SESSION:")
    print("="*60)
    
    next_rec = recommendations[0]
    print(f"📝 Session: {next_rec['session']}")
    print(f"⚡ Priority: {next_rec['priority']}")
    print(f"⏰ Duration: {next_rec['time']}")
    print(f"🎯 Goal: {next_rec['description']}")
    print(f"💻 Command: {next_rec['command']}")
    
    # Interactive menu
    print(f"\n" + "="*60)
    print("CHOOSE YOUR ACTION:")
    print("="*60)
    print("1. Run recommended session")
    print("2. Run specific session")
    print("3. Show detailed status")
    print("4. Exit")
    
    try:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            run_recommended_session(next_rec)
        elif choice == '2':
            show_session_menu()
        elif choice == '3':
            show_detailed_status()
        elif choice == '4':
            print("👋 Goodbye! Resume anytime with: python run_sessions.py")
        else:
            print("❌ Invalid choice")
            
    except KeyboardInterrupt:
        print("\n👋 Session interrupted. Resume anytime!")

def run_recommended_session(recommendation):
    """Run the recommended session"""
    
    print(f"\n🚀 STARTING: {recommendation['session']}")
    print("="*60)
    
    # Map commands to session scripts
    command_map = {
        'python prepare_data.py': 'python session1_foundation.py',
        'python train.py': 'python session1_foundation.py',
        'python progressive_train.py': 'python session2_advanced.py',
        'python phase3_pipeline.py': 'python session3_ml_features.py',
        'python phase4_pipeline.py': 'python session4_final_ensemble.py'
    }
    
    session_command = command_map.get(recommendation['command'], recommendation['command'])
    
    print(f"Running: {session_command}")
    print(f"Expected duration: {recommendation['time']}")
    print(f"Goal: {recommendation['description']}")
    
    confirm = input(f"\nProceed? (y/n): ").lower().strip()
    if confirm == 'y':
        try:
            os.system(session_command)
        except KeyboardInterrupt:
            print("\n⏸️  Session interrupted")
    else:
        print("Session cancelled")

def show_session_menu():
    """Show menu to select specific session"""
    
    print(f"\n📋 SELECT SESSION TO RUN:")
    print("="*60)
    print("1. Session 1: Foundation (Data + Baseline) - 2-3 hours")
    print("2. Session 2: Advanced Training (Progressive) - 3-4 hours") 
    print("3. Session 3: ML Features (Feature + ML) - 2-3 hours")
    print("4. Session 4: Final Ensemble (Multi-model + ONNX) - 4-6 hours")
    print("5. Back to main menu")
    
    try:
        choice = input("\nEnter session number (1-5): ").strip()
        
        session_commands = {
            '1': 'python session1_foundation.py',
            '2': 'python session2_advanced.py', 
            '3': 'python session3_ml_features.py',
            '4': 'python session4_final_ensemble.py'
        }
        
        if choice in session_commands:
            print(f"\n🚀 Running Session {choice}...")
            os.system(session_commands[choice])
        elif choice == '5':
            return
        else:
            print("❌ Invalid choice")
            
    except KeyboardInterrupt:
        print("\n👋 Cancelled")

def show_detailed_status():
    """Show detailed status and file information"""
    
    manager = SessionManager()
    
    print(f"\n📊 DETAILED STATUS REPORT:")
    print("="*60)
    
    # Check all key files
    key_files = {
        'Data Files': ['meta_preprocessed.csv', 'train_meta.csv', 'val_meta.csv', 'test_meta.csv'],
        'Phase 1 Models': ['best_model.pth', 'training_results.json'],
        'Phase 2 Models': ['best_progressive_model.pth', 'progressive_training_results.json'],
        'Phase 3 Features': ['all_features.pkl', 'phase3_results.json', 'phase3_models/'],
        'Phase 4 Final': ['phase4_final_results.json', 'phase4_ensemble/'],
        'ONNX Models': [f for f in os.listdir('.') if f.endswith('.onnx')]
    }
    
    for category, files in key_files.items():
        print(f"\n{category}:")
        if not files:
            print("   (No files in this category)")
            continue
            
        for file in files:
            if os.path.exists(file):
                if os.path.isfile(file):
                    size_mb = os.path.getsize(file) / (1024 * 1024)
                    print(f"   ✅ {file} ({size_mb:.1f}MB)")
                else:
                    print(f"   ✅ {file} (directory)")
            else:
                print(f"   ❌ {file} (missing)")
    
    # Performance summary
    print(f"\n📈 PERFORMANCE PROGRESSION:")
    completed_phases = manager.progress.get('completed_phases', [])
    
    for phase in completed_phases:
        perf = phase.get('performance', {})
        if perf:
            acc = perf.get('accuracy', 'N/A')
            f1 = perf.get('f1', 'N/A')
            print(f"   {phase['phase']}: Acc={acc}, F1={f1}")
        else:
            print(f"   {phase['phase']}: Completed")
    
    # Next steps
    next_steps = manager.progress.get('next_steps', [])
    if next_steps:
        print(f"\n🎯 NEXT STEPS:")
        for i, step in enumerate(next_steps, 1):
            print(f"   {i}. {step}")

if __name__ == "__main__":
    main()