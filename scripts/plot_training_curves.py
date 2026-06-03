"""
Visualize training curves from training log
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import src.consts as consts

def plot_training_curves(s2_level=10):
    """Create training curve plots"""
    
    # Load training log
    root_dir = Path(__file__).resolve().parent.parent
    outputs_dir = root_dir / "outputs"
    log_path = consts.output_path_with_model("training_log", ".csv")
    legacy_log_path = outputs_dir / "training_log.csv"
    
    if not log_path.exists() and legacy_log_path.exists():
        log_path = legacy_log_path

    if not log_path.exists():
        print(f"❌ Training log not found: {log_path}")
        print("\nAvailable logs:")
        for log_file in outputs_dir.glob("training_log*.csv"):
            print(f"  - {log_file.name}")
        return
    
    df = pd.read_csv(log_path)
    
    print(f"Loaded training log with {len(df)} epochs")
    print(f"Columns: {', '.join(df.columns)}")
    print()
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Krzywe treningowe - poziom S2 {s2_level}', fontsize=16, fontweight='bold')
    
    # 1. Accuracy
    ax = axes[0, 0]
    ax.plot(df['epoch'], df['accuracy'], 'b-o', label='Dokladnosc treningowa', linewidth=2, markersize=6)
    ax.plot(df['epoch'], df['val_accuracy'], 'r-s', label='Dokladnosc walidacyjna', linewidth=2, markersize=6)
    ax.set_xlabel('Epoka', fontsize=12)
    ax.set_ylabel('Dokladnosc', fontsize=12)
    ax.set_title('Dokladnosc Top-1', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    # 2. Top-5 Accuracy
    ax = axes[0, 1]
    if 'top5_accuracy' in df.columns and 'val_top5_accuracy' in df.columns:
        ax.plot(df['epoch'], df['top5_accuracy'], 'b-o', label='Top-5 trening', linewidth=2, markersize=6)
        ax.plot(df['epoch'], df['val_top5_accuracy'], 'r-s', label='Top-5 walidacja', linewidth=2, markersize=6)
    elif 'top_5_accuracy' in df.columns and 'val_top_5_accuracy' in df.columns:
        ax.plot(df['epoch'], df['top_5_accuracy'], 'b-o', label='Top-5 trening', linewidth=2, markersize=6)
        ax.plot(df['epoch'], df['val_top_5_accuracy'], 'r-s', label='Top-5 walidacja', linewidth=2, markersize=6)
    ax.set_xlabel('Epoka', fontsize=12)
    ax.set_ylabel('Dokladnosc Top-5', fontsize=12)
    ax.set_title('Dokladnosc Top-5', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    # 3. Loss
    ax = axes[1, 0]
    ax.plot(df['epoch'], df['loss'], 'b-o', label='Strata treningowa', linewidth=2, markersize=6)
    ax.plot(df['epoch'], df['val_loss'], 'r-s', label='Strata walidacyjna', linewidth=2, markersize=6)
    ax.set_xlabel('Epoka', fontsize=12)
    ax.set_ylabel('Strata', fontsize=12)
    ax.set_title('Strata (rzadka krosentropia kategorialna)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # 4. Summary stats
    ax = axes[1, 1]
    ax.axis('off')
    
    best_epoch = df.loc[df['val_accuracy'].idxmax()]
    
    summary_text = f"""
    PODSUMOWANIE TRENINGU
    ════════════════════════════════
    
    Liczba epok: {len(df)}
    
    Najlepsza walidacja (epoka {int(best_epoch['epoch'])}):
    • Dokladnosc Top-1: {best_epoch['val_accuracy']:.2%}
    • Dokladnosc Top-5: {best_epoch.get('val_top5_accuracy', best_epoch.get('val_top_5_accuracy', 0)):.2%}
    • Strata: {best_epoch['val_loss']:.4f}
    
    Wynik koncowy (epoka {int(df.iloc[-1]['epoch'])}):
    • Dokladnosc treningowa: {df.iloc[-1]['accuracy']:.2%}
    • Dokladnosc walidacyjna: {df.iloc[-1]['val_accuracy']:.2%}
    
    Kontrola przeuczenia:
    • Luka trening-walidacja: {(df.iloc[-1]['accuracy'] - df.iloc[-1]['val_accuracy']):.2%}
    """
    
    ax.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', 
            facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    # Save plot in outputs root and outputs/plots
    output_path_root = outputs_dir / consts.with_model_suffix(f'training_curves_l{s2_level}', '.png')
    output_path_plots = outputs_dir / 'plots' / consts.with_model_suffix(f'training_curves_l{s2_level}', '.png')
    output_path_plots.parent.mkdir(exist_ok=True)

    plt.savefig(output_path_root, dpi=150, bbox_inches='tight')
    plt.savefig(output_path_plots, dpi=150, bbox_inches='tight')
    print(f"✓ Training curves saved to: {output_path_root}")
    print(f"✓ Training curves saved to: {output_path_plots}")
    
    plt.show()

if __name__ == "__main__":
    import sys
    level = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    plot_training_curves(s2_level=level)
