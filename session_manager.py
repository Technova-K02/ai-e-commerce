"""
Session Manager: Track progress and resume from checkpoints across sessions
"""
import os
import json
import datetime
from pathlib import Path

class SessionManager:
    """Manage training progress across multiple sessions"""
    
    def __init__(self, checkpoint_file='session_progress.json'):
        self.checkpoint_file = checkpoint_file
        self.progress = self.load_progress()
    
    def load_progress(self):
        """Load existing progress or create new"""
        if os.path.exists(self.checkpoint_file):
            with open(self.checkpoint_file, 'r') as f:
                progress = json.load(f)
            print(f"📋 Loaded existing progress from {self.checkpoint_file}")
            return progress
        else:
            progress = {
                'created': str(datetime.datetime.now()),
                'sessions': [],
                'completed_phases': [],
                'current_phase': None,
                'files_created': [],
                'next_steps': []
            }
            self.save_progress(progress)
            print(f"📋 Created new progress tracker: {self.checkpoint_file}")
            return progress
    
    def save_progress(self, progress=None):
        """Save current progress"""
        if progress is None:
            progress = self.progress
        
        progress['last_updated'] = str(datetime.datetime.now())
        
        with open(self.checkpoint_file, 'w') as f:
            json.dump(progress, f, indent=2)
    
    def start_session(self, session_name):
        """Start a new session"""
        session_info = {
            'name': session_name,
            'start_time': str(datetime.datetime.now()),
            'completed_steps': []
        }
        self.progress['sessions'].append(session_info)
        self.save_progress()
        print(f"🚀 Started session: {session_name}")
    
    def complete_step(self, step_name, files_created=None, notes=None):
        """Mark a step as completed"""
        step_info = {
            'step': step_name,
            'completed_at': str(datetime.datetime.now()),
            'files_created': files_created or [],
            'notes': notes
        }
        
        # Add to current session
        if self.progress['sessions']:
            self.progress['sessions'][-1]['completed_steps'].append(step_info)
        
        # Add files to global list
        if files_created:
            self.progress['files_created'].extend(files_created)
        
        self.save_progress()
        print(f"✅ Completed: {step_name}")
        if files_created:
            print(f"   Files: {', '.join(files_created)}")
    
    def complete_phase(self, phase_name, performance=None):
        """Mark a phase as completed"""
        phase_info = {
            'phase': phase_name,
            'completed_at': str(datetime.datetime.now()),
            'performance': performance
        }
        self.progress['completed_phases'].append(phase_info)
        self.save_progress()
        print(f"🎯 Phase completed: {phase_name}")
        if performance:
            print(f"   Performance: {performance}")
    
    def set_next_steps(self, steps):
        """Set next steps for continuation"""
        self.progress['next_steps'] = steps
        self.save_progress()
    
    def get_status(self):
        """Get current status and next steps"""
        print("\n" + "="*60)
        print("SESSION PROGRESS STATUS")
        print("="*60)
        
        print(f"📅 Created: {self.progress['created']}")
        print(f"🔄 Last updated: {self.progress.get('last_updated', 'Never')}")
        print(f"📊 Sessions completed: {len(self.progress['sessions'])}")
        
        print(f"\n✅ Completed phases:")
        for phase in self.progress['completed_phases']:
            perf = phase.get('performance', {})
            if perf:
                print(f"   {phase['phase']}: Acc={perf.get('accuracy', 'N/A')}, F1={perf.get('f1', 'N/A')}")
            else:
                print(f"   {phase['phase']}")
        
        print(f"\n📁 Files created: {len(self.progress['files_created'])}")
        key_files = [f for f in self.progress['files_created'] 
                    if any(ext in f for ext in ['.pth', '.onnx', '.json', '.csv'])]
        for file in key_files[-10:]:  # Show last 10 key files
            if os.path.exists(file):
                size = os.path.getsize(file) / (1024*1024)
                print(f"   ✅ {file} ({size:.1f}MB)")
            else:
                print(f"   ❌ {file} (missing)")
        
        print(f"\n🎯 Next steps:")
        for i, step in enumerate(self.progress['next_steps'], 1):
            print(f"   {i}. {step}")
        
        return self.progress
    
    def check_files_exist(self, required_files):
        """Check if required files exist"""
        missing = []
        existing = []
        
        for file in required_files:
            if os.path.exists(file):
                existing.append(file)
            else:
                missing.append(file)
        
        return existing, missing
    
    def recommend_next_session(self):
        """Recommend what to do in next session"""
        completed_phases = [p['phase'] for p in self.progress['completed_phases']]
        
        recommendations = []
        
        # Check data preparation
        data_files = ['train_meta.csv', 'val_meta.csv', 'test_meta.csv']
        existing_data, missing_data = self.check_files_exist(data_files)
        
        if missing_data:
            recommendations.append({
                'session': 'Data Preparation',
                'command': 'python prepare_data.py',
                'time': '30 minutes',
                'priority': 'HIGH',
                'description': 'Create stratified data splits'
            })
        
        # Check Phase 1
        phase1_files = ['best_model.pth']
        existing_p1, missing_p1 = self.check_files_exist(phase1_files)
        
        if 'Phase 1' not in completed_phases and missing_p1:
            recommendations.append({
                'session': 'Phase 1 - Baseline',
                'command': 'python train.py',
                'time': '2-3 hours',
                'priority': 'HIGH',
                'description': 'Train baseline EfficientNet-B4 model'
            })
        
        # Check Phase 2
        phase2_files = ['best_progressive_model.pth']
        existing_p2, missing_p2 = self.check_files_exist(phase2_files)
        
        if 'Phase 2' not in completed_phases and missing_p2:
            recommendations.append({
                'session': 'Phase 2 - Advanced Training',
                'command': 'python progressive_train.py',
                'time': '3-4 hours',
                'priority': 'HIGH',
                'description': 'Progressive training with advanced techniques'
            })
        
        # Check Phase 3
        phase3_files = ['phase3_results.json', 'all_features.pkl']
        existing_p3, missing_p3 = self.check_files_exist(phase3_files)
        
        if 'Phase 3' not in completed_phases and missing_p3:
            recommendations.append({
                'session': 'Phase 3 - ML Ensemble',
                'command': 'python phase3_pipeline.py',
                'time': '2-3 hours',
                'priority': 'MEDIUM',
                'description': 'Feature extraction + traditional ML'
            })
        
        # Check Phase 4
        phase4_files = ['phase4_final_results.json']
        existing_p4, missing_p4 = self.check_files_exist(phase4_files)
        onnx_files = [f for f in os.listdir('.') if f.endswith('.onnx')]
        
        if 'Phase 4' not in completed_phases and (missing_p4 or not onnx_files):
            recommendations.append({
                'session': 'Phase 4 - Final Ensemble',
                'command': 'python phase4_pipeline.py',
                'time': '4-6 hours',
                'priority': 'HIGH',
                'description': 'Multi-model ensemble + ONNX export'
            })
        
        return recommendations

def create_session_plan():
    """Create optimal session breakdown plan"""
    
    sessions = [
        {
            'name': 'Session 1: Foundation',
            'duration': '2-3 hours',
            'steps': [
                'python prepare_data.py  # 30 min',
                'python train.py  # 2-3 hours'
            ],
            'outputs': ['train_meta.csv', 'val_meta.csv', 'test_meta.csv', 'best_model.pth'],
            'checkpoint': 'Phase 1 complete - baseline model trained'
        },
        {
            'name': 'Session 2: Advanced Training',
            'duration': '3-4 hours',
            'steps': [
                'python progressive_train.py  # 3-4 hours'
            ],
            'outputs': ['best_progressive_model.pth', 'progressive_training_history.png'],
            'checkpoint': 'Phase 2 complete - advanced model with ~90% accuracy'
        },
        {
            'name': 'Session 3: ML Features',
            'duration': '2-3 hours',
            'steps': [
                'python phase3_pipeline.py  # 2-3 hours'
            ],
            'outputs': ['all_features.pkl', 'phase3_results.json', 'phase3_models/'],
            'checkpoint': 'Phase 3 complete - ML ensemble with ~92% accuracy'
        },
        {
            'name': 'Session 4: Final Ensemble',
            'duration': '4-6 hours',
            'steps': [
                'python phase4_pipeline.py  # 4-6 hours'
            ],
            'outputs': ['compact_final.onnx', 'phase4_final_results.json'],
            'checkpoint': 'Phase 4 complete - Competition ready with 94%+ accuracy'
        }
    ]
    
    return sessions

if __name__ == "__main__":
    # Demo usage
    manager = SessionManager()
    
    # Show current status
    manager.get_status()
    
    # Get recommendations
    recommendations = manager.recommend_next_session()
    
    print(f"\n🎯 RECOMMENDED NEXT SESSION:")
    print("="*60)
    
    if recommendations:
        next_rec = recommendations[0]
        print(f"Session: {next_rec['session']}")
        print(f"Command: {next_rec['command']}")
        print(f"Time: {next_rec['time']}")
        print(f"Priority: {next_rec['priority']}")
        print(f"Description: {next_rec['description']}")
    else:
        print("🎉 All phases completed! Ready for competition!")
    
    # Show session plan
    print(f"\n📋 COMPLETE SESSION PLAN:")
    print("="*60)
    
    sessions = create_session_plan()
    for i, session in enumerate(sessions, 1):
        print(f"\n{i}. {session['name']} ({session['duration']})")
        for step in session['steps']:
            print(f"   {step}")
        print(f"   → {session['checkpoint']}")