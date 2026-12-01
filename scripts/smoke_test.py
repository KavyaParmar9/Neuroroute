"""Quick end-to-end check: calculator path, small model, escalation, spend tracking."""
from neuroroute.router import NeuroRoute

nr = NeuroRoute(allow_cloud=False)
for q in ["What is 17*23?", "Hi! How are you today?", "What is the capital of Japan?",
          "A shop sells pens at 12 rupees each. Ravi buys 7 pens and pays with a 100 rupee note. How much change does he get?"]:
    tr = nr.answer(q)
    print(f"\nQ: {q}\n  type={tr.task_type} tier={tr.final_tier} conf={tr.confidence:.2f} "
          f"latency={tr.latency_s:.2f}s cost=${tr.cost_usd:.7f} stop={tr.stop_reason}")
    for s in tr.steps:
        print(f"   - {s.kind:<8} {s.tier:<4} {s.latency_s:6.2f}s conf={s.confidence} {s.detail}")
    print(f"  A: {tr.answer[:200]}")
print("\nspend:", nr.llm.spend_summary())
