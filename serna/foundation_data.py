"""Prepare document-held-out prose and short-answer data for custom Serena."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import tarfile
from urllib.parse import urlsplit

from tokenizers import Tokenizer


SOURCES = {
    'fineweb': ('https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu', 'ODC-By 1.0'),
    'finemath': ('https://huggingface.co/datasets/HuggingFaceTB/finemath', 'ODC-By 1.0'),
    'arithmetic': ('https://www.gutenberg.org/ebooks/68662', 'Public domain in the US'),
    'geometry': ('https://www.gutenberg.org/ebooks/54300', 'Public domain in the US'),
    'calculation': ('https://www.gutenberg.org/ebooks/65078', 'Public domain in the US'),
    'ropes': ('https://registry.opendata.aws/allenai-ropes/', 'CC BY 4.0'),
    'squad': ('https://rajpurkar.github.io/SQuAD-explorer/', 'CC BY-SA 4.0'),
}


def clean(text):
    return ' '.join(text.replace('\u00ad', '').split())


def fingerprint(text):
    return sha256(clean(text).casefold().encode()).hexdigest()


def prose(text, minimum=70):
    words = text.split()
    return (len(words) >= minimum and sum(word.isalpha() for word in words) >= len(words) * 0.55
            and len(re.findall(r'[.!?](?:\s|$)', text)) >= 3)


def web_documents(directory, source):
    for path in sorted(directory.glob(f'{source}-*.json')):
        for entry in json.loads(path.read_text(encoding='utf-8'))['rows']:
            row = entry['row']
            url = row['url']
            host = (urlsplit(url).hostname or '').removeprefix('www.')
            raw = clean(row['text'])
            if not host or row.get('int_score', 0) < (3 if source == 'fineweb' else 4) or not prose(raw):
                continue
            sentences = re.split(r'(?<=[.!?])\s+', raw)
            passage = sentences[0]
            for sentence in sentences[1:]:
                if len(passage) + len(sentence) > 5600:
                    break
                passage += ' ' + sentence
            if 0 < len(passage) <= 5600 and prose(passage):
                split = 'validation' if int(fingerprint(host)[:8], 16) % 10 == 0 else 'train'
                yield split, source, url, str(entry['row_idx']), passage


def book_passages(directory, title, split):
    raw = (directory / f'{title}.txt').read_text(encoding='utf-8-sig')
    body = re.split(r'^\*\*\* START OF .*\*\*\*\s*$', raw, maxsplit=1, flags=re.M)[1]
    body = re.split(r'^\*\*\* END OF .*\*\*\*\s*$', body, maxsplit=1, flags=re.M)[0]
    pending = ''
    for index, paragraph in enumerate(re.split(r'\n\s*\n', body)):
        paragraph = clean(re.sub(r'\[(?:Illustration|Pg\b)[^\]]*\]', '', paragraph))
        if len(paragraph) + len(pending) > 3000 and prose(pending, minimum=45):
            yield split, title, SOURCES[title][0], str(index), pending
            pending = ''
        pending = clean(f'{pending} {paragraph}')
        if len(pending) >= 900 and prose(pending, minimum=45):
            yield split, title, SOURCES[title][0], str(index), pending
            pending = ''
    if prose(pending, minimum=45):
        yield split, title, SOURCES[title][0], 'end', pending


def question_rows(data, family):
    for article in data['data']:
        for paragraph in article['paragraphs']:
            if family == 'ropes':
                background = clean(paragraph['background'])
                situation = clean(paragraph['situation'])
                passage = f'Background: {background} Situation: {situation}'
                group = fingerprint(background) if background else fingerprint(situation)
            else:
                passage = clean(paragraph['context'])
                group = fingerprint(article['title'])
            for qa in paragraph['qas']:
                answers = list(dict.fromkeys(clean(answer['text']) for answer in qa['answers'] if clean(answer['text'])))
                if passage and answers:
                    yield {'id': qa['id'], 'family': family, 'group': group, 'passage': passage,
                           'question': clean(qa['question']), 'answers': answers}


def clean_questions(rows, tokenizer, max_length, rng):
    rng.shuffle(rows)
    seen = set()
    result = []
    for row in rows:
        key = (fingerprint(row['passage']), fingerprint(row['question']))
        if key in seen or not row['question']:
            continue
        prompt = f"Question: {row['question']}\nPassage: {row['passage']}\nAnswer:"
        prompt_length = len(tokenizer.encode(prompt, add_special_tokens=False).ids) + 1
        answers = [len(tokenizer.encode(' ' + answer, add_special_tokens=False).ids) for answer in row['answers']]
        if min(answers) <= 12 and prompt_length + min(answers) <= max_length:
            result.append(row)
            seen.add(key)
    return result


def read_ropes(directory, split):
    with tarfile.open(directory / 'ropes.tar.gz', 'r:*') as archive:
        member = f'ropes-train-dev-v1.0/{split}-v1.0.json'
        with archive.extractfile(member) as handle:
            return json.load(handle)


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepare(args):
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rng = random.Random(21)
    prior = {fingerprint(line) for line in args.prior_prose.read_text(encoding='utf-8-sig').splitlines() if line}
    pool = {split: [] for split in ('train', 'validation')}
    documents = [*web_documents(args.sources, 'fineweb'), *web_documents(args.sources, 'finemath'),
                 *book_passages(args.sources, 'arithmetic', 'train'),
                 *book_passages(args.sources, 'geometry', 'train'),
                 *book_passages(args.sources, 'calculation', 'validation')]
    seen = set()
    for split, source, url, identifier, passage in sorted(documents, key=lambda row: row[0] != 'validation'):
        digest = fingerprint(passage)
        if digest in seen or (split == 'validation' and digest in prior):
            continue
        seen.add(digest)
        pool[split].append((source, url, identifier, digest, passage))

    qa = {split: [] for split in pool}
    for family in ('squad', 'ropes'):
        if family == 'ropes':
            train_data, validation_data = (read_ropes(args.sources, split) for split in ('train', 'dev'))
        else:
            train_data, validation_data = (
                json.loads((args.squad / f'{split}-v1.1.json').read_text(encoding='utf-8-sig'))
                for split in ('train', 'dev')
            )
        train, validation = (list(question_rows(data, family)) for data in (train_data, validation_data))
        held_groups = {row['group'] for row in validation}
        held_passages = {fingerprint(row['passage']) for row in validation}
        train = [row for row in train if row['group'] not in held_groups and fingerprint(row['passage']) not in held_passages]
        rng.shuffle(train)
        qa['train'].extend(clean_questions(train[:18000], tokenizer, args.reading_length, rng)[:8000])
        qa['validation'].extend(clean_questions(validation, tokenizer, args.reading_length, rng))

    args.output.mkdir(parents=True)
    report = {'reading_length': args.reading_length, 'sources': SOURCES, 'splits': {}}
    for split, records in pool.items():
        rng.shuffle(records)
        encoded = tokenizer.encode_batch([record[-1] for record in records], add_special_tokens=False)
        tokens = Counter()
        for record, encoding in zip(records, encoded):
            tokens[record[0]] += len(encoding.ids) + 1
        if not records or not qa[split]:
            raise ValueError(f'Empty {split} data.')
        (args.output / f'{split}.txt').write_text(''.join(record[-1] + '\n' for record in records), encoding='utf-8')
        write_jsonl(args.output / f'{split}-prose-sources.jsonl', (
            dict(source=source, url=url, identifier=identifier, sha256_normalized_text=digest)
            for source, url, identifier, digest, _ in records
        ))
        write_jsonl(args.output / f'{split}-reading.jsonl', qa[split])
        report['splits'][split] = {
            'prose_records': dict(Counter(record[0] for record in records)),
            'prose_token_counts': dict(tokens),
            'reading_questions': dict(Counter(row['family'] for row in qa[split])),
            'reading_document_groups': dict(Counter(family for family, _ in {(r['family'], r['group']) for r in qa[split]})),
        }
    summary = json.dumps(report, indent=2) + '\n'
    (args.output / 'manifest.json').write_text(summary, encoding='utf-8')
    print(summary, end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--squad', type=Path, required=True)
    parser.add_argument('--prior-prose', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reading-length', type=int, default=448)
    prepare(parser.parse_args())
