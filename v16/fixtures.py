"""Prepare public benchmark inputs offline. No Python in the inference path."""
from pathlib import Path
import subprocess
import json
import pyarrow.parquet as pq

base = Path(__file__).resolve().parent
local = base / 'local'
local.mkdir(exist_ok=True)
sources = {
    'mmlu': ('TIGER-Lab/MMLU-Pro', 'b189ec765aa7ed75c8acfea42df31fdae71f97be',
             'data/test-00000-of-00001.parquet'),
    'medqa': ('GBaker/MedQA-USMLE-4-options', '0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18',
              'phrases_no_exclude_test.jsonl'),
    'math500': ('HuggingFaceH4/MATH-500', '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be',
                'test.jsonl'),
}
selection = json.loads((base / 'sample.json').read_text())
items = []
for suite, (repo, rev, name) in sources.items():
    path = local / (repo.split('/')[-1] + Path(name).suffix)
    if not path.exists():
        url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}'
        tmp = path.with_suffix('.tmp')
        subprocess.run(['curl', '-fsSL', '--retry', '3', url, '-o', str(tmp)], check=True)
        tmp.rename(path)
    if suite == 'mmlu':
        rows = {str(q['question_id']): q for q in pq.read_table(path).to_pylist()}
    else:
        rows = {str(i) if suite == 'medqa' else q['unique_id']: q
                for i, q in enumerate(map(json.loads, path.open()))}
    assert len(set(selection[suite])) == len(selection[suite])
    for key in selection[suite]:
        q = rows[key]
        if suite == 'math500':
            text = q['problem'] + '\nEnd with your final answer in \\boxed{}.'
            answer = q['answer']
        else:
            if suite == 'mmlu':
                opts = {chr(65 + i): v for i, v in enumerate(q['options'])}
                answer = q['answer']
            else:
                opts = {k: v for k, v in sorted(q['options'].items()) if v is not None}
                answer = q['answer_idx']
            assert answer in opts
            text = q['question'] + '\n\n' + '\n'.join(f'{k}. {v}' for k, v in opts.items())
            text += '\n\nEnd your response with Answer: followed by only the option letter.'
        items.append(dict(suite=suite, id=key, text=text, answer=answer))
(local / 'questions.json').write_text(json.dumps(items))
