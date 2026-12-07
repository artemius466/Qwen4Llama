import ast
import base64
from functools import lru_cache
import hashlib
import io
import json
import operator
import re

from .common import CONTEXT, ConfigError, fingerprint


VERSION = 1
SEEDS = (1771, 2377, 7411)
FINAL_INPUT, FINAL_OUTPUT = CONTEXT - 256, 256
QUALITY_BUDGET = 1536
MARKER = "QWEN_CONFIGURATOR_INSERT_FIXTURE_HERE"
SYSTEM = "You are a software engineer. Follow the requested output format exactly."
BOUNDARY = (
    "Repair this function. Return the complete Python function only, with optional Markdown fences. "
    "Inputs are a list of integers and an integer index. Return the element at a valid nonnegative "
    "index, and return None for an empty list, a negative index or an out-of-range index.\n\n"
    "def lookup(items, index):\n    if index <= len(items):\n        return items[index]\n    return None\n"
)
CROSS_FILE = (
    "Migrate a three-file Python project to a new API. In rates.py change "
    "quote(cents, fee) to quote(cents, fee, discount) and return cents + fee - discount. "
    "Preserve quote_legacy(cents, fee), which returns cents * 2 + fee. Update both callers to "
    "pass the discount argument of 5 for retail and 11 for wholesale. "
    "Return a single JSON object with exactly three keys rates.py, retail.py, wholesale.py. "
    "Each value is the complete Python file as a string.\n\n"
    "# rates.py\ndef quote(cents, fee):\n    return cents + fee\n"
    "def quote_legacy(cents, fee):\n    return cents * 2 + fee\n"
    "# retail.py\nfrom rates import quote\ndef total(cents):\n    return quote(cents, 9)\n"
    "# wholesale.py\nfrom rates import quote\ndef total(cents):\n    return quote(cents, 3)\n"
)
CONTINUE = "The implementation is committed. Return JSON with keys retail and wholesale for the two totals at 100 cents."


def conversation(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


@lru_cache(maxsize=3)
def source_fixture(variant):
    return "".join(
        f"\n# services/group_{(i + variant) % 12}/module_{i:04d}.py\n"
        f"from collections.abc import Iterable\n"
        f"DEFAULT_LIMIT_{i} = {(i * 13 + variant) % 127}\n"
        f"def normalize_{i}(entries: Iterable[int], limit: int = DEFAULT_LIMIT_{i}) -> list[int]:\n"
        f"    values = [abs(entry - {i + variant}) for entry in entries if entry is not None]\n"
        f"    return sorted(values)[:max(0, limit)]\n"
        for i in range(5000)
    )


def identity():
    return fingerprint({"version": VERSION, "seeds": SEEDS, "lengths": (2048, 16384, FINAL_INPUT, FINAL_OUTPUT),
                        "prompts": (SYSTEM, BOUNDARY, CROSS_FILE, CONTINUE, QUALITY_BUDGET),
                        "sources": [hashlib.sha256(source_fixture(i).encode("ascii")).hexdigest() for i in range(3)]})


def _insert(server, messages, target, variant, anchors=()):
    rendered = server.template(messages)
    if rendered.count(MARKER) != 1:
        raise ConfigError("The rendered template did not preserve the synthetic repository position.")
    prefix, suffix = rendered.split(MARKER)
    pre = server.tokens(prefix, special=True)
    tail = server.tokens(suffix)
    anchor_tokens = [server.tokens(anchor) for anchor in anchors]
    space = target - len(pre) - len(tail) - sum(map(len, anchor_tokens))
    if space < 0:
        raise ConfigError("Fixture content exceeds its requested token length.")
    # Token arrays preserve the actual rendered chat controls and the anchored
    # definitions while avoiding a re-tokenization boundary at the final token.
    source = source_fixture(variant)
    filler = server.tokens(source[: max(256, space * 8)])
    if not filler:
        raise ConfigError("Fixture tokenizer returned no source tokens.")
    if len(filler) < space:
        filler = (filler * (space // len(filler) + 1))[:space]
    if not anchor_tokens:
        return pre + filler[:space] + tail
    middle = space // 2
    return pre + anchor_tokens[0] + filler[:middle] + anchor_tokens[1] + filler[middle:space] + anchor_tokens[2] + tail


def timing_tokens(server, length, variant):
    sizes = {0: "pagination", 1: "configuration validation", 2: "error propagation"}
    prompt = (f"Repository snapshot follows.\n{MARKER}\n"
              f"Review the modules and propose a cross-file refactor for {sizes[variant]}. "
              "Give concrete code, tests, and an explanation.")
    return _insert(server, conversation(prompt), length, variant)


def lookup_fixture(server, length, variant):
    names = (f"WINTER_{1903 + variant * 17}", f"ORCHID_{2819 + variant * 19}", f"RIVER_{3919 + variant * 23}")
    values = (347 + variant * 19, 928 + variant * 23, 169 + variant * 29)
    anchors = [f"\n# audit/constants_{i}.py\n{name} = {value}\n"
               for i, (name, value) in enumerate(zip(names, values))]
    anchors[0] += "HARBOR_5201 = 617\n"
    question = (f"Repository snapshot follows.\n{MARKER}\n"
                "The final caller imports " + ", ".join(names) +
                ". Resolve those definitions and return a JSON object with the three literal values and exactly those keys.")
    return _insert(server, conversation(question), length, variant, anchors), dict(zip(names, values))


def answer_content(result):
    content = result["choices"][0]["message"].get("content", "") if "choices" in result else result.get("content", "")
    return (content or "").rsplit("</think>", 1)[-1].strip()


def unfence(text):
    match = re.fullmatch(r"```[^\n]*\n(.*?)\n?```", text.strip(), re.DOTALL)
    return (match.group(1) if match else text).strip()


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
           ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Is: operator.is_, ast.IsNot: operator.is_not}


def expression(node, scope):
    match node:
        case ast.Constant(value=value) if value is None or type(value) in (bool, int):
            if type(value) is int and abs(value) > 1_000_000:
                raise ValueError("unbounded literal")
            return value
        case ast.Name(id=name):
            return scope[name]
        case ast.UnaryOp(op=ast.Not(), operand=value):
            return not expression(value, scope)
        case ast.UnaryOp(op=ast.USub(), operand=value):
            return -expression(value, scope)
        case ast.Subscript(value=value, slice=index):
            return expression(value, scope)[expression(index, scope)]
        case ast.BinOp(left=left, op=op, right=right) if type(op) in BINARY:
            a, b = expression(left, scope), expression(right, scope)
            if type(a) is not int or type(b) is not int or max(abs(a), abs(b)) > 1_000_000:
                raise ValueError("unbounded arithmetic")
            return BINARY[type(op)](a, b)
        case ast.Compare(left=left, ops=ops, comparators=right):
            left = expression(left, scope)
            for op, value in zip(ops, right):
                current = expression(value, scope)
                if not COMPARE[type(op)](left, current):
                    return False
                left = current
            return True
        case ast.BoolOp(op=ast.And(), values=values):
            return all(expression(value, scope) for value in values)
        case ast.BoolOp(op=ast.Or(), values=values):
            return any(expression(value, scope) for value in values)
        case ast.IfExp(test=test, body=yes, orelse=no):
            return expression(yes if expression(test, scope) else no, scope)
        case ast.Call(func=ast.Name(id=name), args=args, keywords=keywords) if name in scope and callable(scope[name]):
            if any(not item.arg for item in keywords):
                raise ValueError("dynamic keyword arguments")
            return scope[name](*(expression(value, scope) for value in args),
                               **{item.arg: expression(item.value, scope) for item in keywords})
    raise ValueError("unsupported fixture expression")


def statements(body, scope):
    for node in body:
        match node:
            case ast.Return(value=value):
                return True, expression(value, scope) if value is not None else None
            case ast.If(test=test, body=yes, orelse=no):
                returned, value = statements(yes if expression(test, scope) else no, scope)
                if returned:
                    return True, value
            case ast.Expr(value=ast.Constant(value=str())):
                continue
            case _:
                raise ValueError("unsupported fixture statement")
    return False, None


def module(text, imports=None):
    if len(text) > 8192:
        raise ValueError("fixture answer too large")
    nodes = ast.parse(text)
    if sum(1 for _ in ast.walk(nodes)) > 256:
        raise ValueError("fixture answer too complex")
    scope = {"len": len}
    definitions = {}
    for node in nodes.body:
        match node:
            case ast.ImportFrom(module=name, level=0, names=names) if imports and name in imports:
                for item in names:
                    scope[item.asname or item.name] = imports[name][item.name]
            case ast.FunctionDef(name=name, args=args, body=body, decorator_list=[]) if not (
                args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults
            ):
                parameters = [item.arg for item in args.args]

                def call(*values, _parameters=parameters, _body=body, **kwargs):
                    supplied = dict(zip(_parameters, values))
                    if len(values) > len(_parameters) or set(supplied) & set(kwargs):
                        raise ValueError("wrong number of fixture arguments")
                    supplied.update(kwargs)
                    if set(supplied) != set(_parameters):
                        raise ValueError("wrong fixture arguments")
                    return statements(_body, {**scope, **supplied})[1]

                definitions[name] = call
            case _:
                raise ValueError("unsupported fixture module")
    return definitions


def check_boundary(text):
    fixed = module(unfence(text))["lookup"]
    return all(fixed(items, index) == expected for items, index, expected in (
        ([], 0, None), ([3, 5], -1, None), ([3, 5], 0, 3), ([3, 5], 1, 5),
        ([3, 5], 2, None), ([3, 5], 9, None),
    ))


def check_cross_file(text):
    files = json.loads(unfence(text))
    if not isinstance(files, dict) or set(files) != {"rates.py", "retail.py", "wholesale.py"}:
        return False
    rates = module(files["rates.py"])
    retail = module(files["retail.py"], {"rates": rates})["total"]
    wholesale = module(files["wholesale.py"], {"rates": rates})["total"]
    return all(rates["quote"](i, 7, 3) == i + 4 and rates["quote_legacy"](i, 7) == 2*i + 7
               and retail(i) == i + 4 and wholesale(i) == i - 8 for i in (0, 100, 875))


def checked(check, text):
    try:
        return bool(check(text))
    except (ValueError, SyntaxError, KeyError, TypeError, IndexError, AttributeError, RecursionError, OverflowError):
        return False


@lru_cache(maxsize=2)
def image_messages(batched=False):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1920, 1440), "#edf1f7")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1920, 150), fill="#1c2755")
    draw.text((64, 42), "Build Monitor", font=ImageFont.load_default(size=60), fill="white")
    for index, (color, word) in enumerate((("#cc3333", "FAIL"), ("#178649", "READY"), ("#1456c8", "WAIT"))):
        x = 70 + 600 * index
        draw.rounded_rectangle((x, 310, x + 525, 1030), fill="white", radius=25)
        draw.rectangle((x + 45, 445, x + 480, 910), fill=color)
        draw.text((x + 45, 350), word, font=ImageFont.load_default(size=45), fill="#1c2755")
    draw.text((85, 1285), "Build code 8472", font=ImageFont.load_default(size=38), fill="#1c2755")
    if batched:
        image = image.resize((544, 448), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    element = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
        *([element] * (6 if batched else 1)),
        {"type": "text", "text": "Which status word labels the green tile and what is the build code? "
                                 'Return JSON with keys "status" (uppercase string) and "code" (integer).'},
    ]}]


def json_matches(text, expected):
    return checked(lambda answer: json.loads(unfence(answer)) == expected, text)
