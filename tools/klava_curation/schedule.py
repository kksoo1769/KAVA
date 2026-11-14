"""Offline capacity estimates; this does not dispatch models or grant capacity."""
import math


def schedule_plan(representatives, text_rows=0, new_attempts=0, concurrency=2,
                  target_days=5, persistent=False, text_batch=1, repair_rate=0.5,
                  audit_seconds=12.7, draft_seconds=14.0, review_seconds=13.2,
                  rounds=1.14, utilization=0.9, overhead_seconds=0):
    if (representatives < 0 or not 0 <= text_rows <= representatives or new_attempts < 0
            or concurrency < 1 or text_batch < 1 or (target_days is not None and target_days <= 0) or not 0 < utilization <= 1
            or not 0 <= repair_rate <= 1 or min(audit_seconds, draft_seconds, review_seconds, rounds) <= 0
            or overhead_seconds < 0):
        raise ValueError('invalid_schedule_inputs')
    calls = representatives - text_rows + math.ceil(text_rows / text_batch)
    saved = 5 if persistent else 0
    audit = max(0.1, audit_seconds - saved)
    draft, review = max(0.1, draft_seconds - saved), max(0.1, review_seconds - saved)
    work = calls * audit + (representatives * repair_rate + new_attempts) * rounds * (draft + review + 1.65)
    remaining = target_days * 86400 - overhead_seconds if target_days is not None else None
    required = math.ceil(work / (remaining * utilization)) if remaining is not None and remaining > 0 else None
    days = (work / (concurrency * utilization) + overhead_seconds) / 86400
    return {'target_days': target_days, 'representative_rows': representatives, 'audit_calls': calls,
            'new_attempts': new_attempts, 'estimated_days': days, 'required_concurrency': required,
            'configured_concurrency': concurrency, 'capacity_estimate_meets_target': days <= target_days if target_days is not None else None,
            'required_finalized_rows_per_second': (representatives + new_attempts) / (target_days * 86400) if target_days is not None else None,
            'assumptions': {'repair_rate': repair_rate, 'rounds': rounds, 'utilization': utilization,
                'audit_seconds': audit_seconds, 'draft_seconds': draft_seconds, 'review_seconds': review_seconds,
                'persistent_process_saving_seconds': saved, 'text_batch_size': text_batch, 'overhead_seconds': overhead_seconds},
            'limitations': ['16행 실증 기반 외삽이며 실제 처리량·복구율·모델 서버 용량은 미확정입니다.',
                '재수정·대체 행·인덱싱·입력 대기·도구 실행·검색 지연·모델 서버의 처리 한도는 별도 실측이 필요합니다.',
                'required_concurrency는 용량 요구치이며 모델 서버의 설정이나 실행 권한을 변경하지 않습니다.']}
