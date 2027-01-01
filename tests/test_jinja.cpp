// The template interpreter against what Python's Jinja2 prints, and limits for hostile templates.
#include "text/jinja.h"
#include "text/json.h"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

using namespace eng::text;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

constexpr const char* kGlobals = R"({"s": "  Hello, World\n", "u": "héllo wörld ✓ 日本", "l": [3, 1, 2],
    "d": {"a": 1, "b": [1, 2, {"c": null}], "items": "x"}, "n": 5, "f": 2.5, "t": true, "z": null, "e": "",
    "msgs": [{"role": "user", "content": "A b"}, {"role": "assistant", "content": "c"}, {"role": "user", "content": "D"}],
    "str": "it's \"q\"\n", "w": "a  b c\td", "csv": "a,b,,c"})";

// Template and result, printed by Jinja2 3.1 with trim_blocks, lstrip_blocks and the tojson of transformers.
constexpr const char* kCases[][2] = {
    {"{{ s }}|{{ s|trim }}|{{ s.strip() }}|{{ s.rstrip('\\n') }}|{{ s.lstrip() }}",
     "  Hello, World\n|Hello, World|Hello, World|  Hello, World|Hello, World\n"},
    {"{{ '<eos{}>'.format(e) }} {{ '{}-{}{}'.format(1, 2.5, t) }} {{ '{} {}'.format('{}', [1, 'x']) }} {{ ''.format(1) }} "
     "{{ '{}'.format(nothing) }}|",
     "<eos> 1-2.5True {} [1, 'x']  |"},
    {"{% filter trim %}  a {{ n }} {% endfilter %}|{% filter upper|replace('B', '-', 1) %}\n{% for i in [1, 2] %}b{{ i }}{% endfor %}"
     "{% endfilter %}|{% filter indent(2) %}a\nb{% endfilter %}|{% set q = 1 %}{% filter trim %}{% set q = 2 %}{{ q }}{% endfilter %}{{ q }}",
     "a 5|-1B2|a\n  b|21"},
    {"{{ u|length }} {{ u[1:4] }} {{ u[::-1] }} {{ u[-2:] }} {{ u|upper if false else 'x' }}",
     "16 éll 本日 ✓ dlröw olléh 日本 x"},
    {"{{ l }} {{ d }} {{ [t, z, f, 'x', str] }} {{ (1,2)|list }}",
     "[3, 1, 2] {'a': 1, 'b': [1, 2, {'c': None}], 'items': 'x'} [True, None, 2.5, 'x', 'it\\'s \"q\"\\n'] [1, 2]"},
    {"{{ d|tojson }} {{ l|tojson(indent=2) }} {{ d|tojson(indent=4) }} {{ str|tojson }} {{ u|tojson(ensure_ascii=true) }}",
     "{\"a\": 1, \"b\": [1, 2, {\"c\": null}], \"items\": \"x\"} [\n  3,\n  1,\n  2\n] {\n    \"a\": 1,\n    \"b\": [\n        1,\n     "
     "   2,\n        {\n            \"c\": null\n        }\n    ],\n    \"items\": \"x\"\n} \"it's \\\"q\\\"\\n\" \"h\\u00e9llo "
     "w\\u00f6rld \\u2713 \\u65e5\\u672c\""},
    {"{{ {'b':1,'a':{'z':1,'y':2}}|tojson(sort_keys=true) }} {{ d|tojson(separators=(',',':')) }}",
     "{\"a\": {\"y\": 2, \"z\": 1}, \"b\": 1} {\"a\":1,\"b\":[1,2,{\"c\":null}],\"items\":\"x\"}"},
    {"{{ 7//2 }} {{ -7//2 }} {{ -7%3 }} {{ 7%-3 }} {{ 7/2 }} {{ 6/2 }} {{ 2*3+4 }} {{ 2+3*4 }} {{ -n }} {{ -n|abs }} {{ 1.5+1 }} {{ "
     "7.5%2 }} {{ 7.5//2 }}",
     "3 -4 2 -2 3.5 3.0 10 14 -5 5 2.5 1.5 3.0"},
    {"{{ 1 < 2 < 3 }} {{ 3 > 2 > 2 }} {{ 1 == 1.0 }} {{ true == 1 }} {{ 'a' < 'b' }} {{ 'a' in 'abc' }} {{ 4 not in l }} {{ 'a' in d }} "
     "{{ not 1 in l }}",
     "True False True True True True True True False"},
    {"{% for x in l %}{{ loop.index }}{{ loop.first }}{{ loop.last }}{{ loop.revindex0 }}{{ loop.previtem|default('-') }}{{ "
     "loop.nextitem }};{% endfor %}",
     "1TrueFalse2-1;2FalseFalse132;3FalseTrue01;"},
    {"{% for x in l if x > 1 %}{{ loop.index0 }}/{{ loop.length }}={{ x }} {% else %}none{% endfor %}",
     "0/2=3 1/2=2 "},
    {"{% for x in [] %}a{% else %}empty{% endfor %}",
     "empty"},
    {"{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}{% for k in d %}{{ k }}{% endfor %}",
     "a=1;b=[1, 2, {'c': None}];items=x;abitems"},
    {"{% for a, b in [[1,2],[3,4]] %}{{ a+b }},{% endfor %}",
     "3,7,"},
    {"{% set ns = namespace(x=1, y=[]) %}{% for i in range(5) %}{% set ns.x = ns.x + i %}{% set ns.y = ns.y + [i] %}{% endfor %}{{ ns.x "
     "}} {{ ns.y }}",
     "11 [0, 1, 2, 3, 4]"},
    {"{% set q = 1 %}{% for i in [1,2] %}{% set q = q + 1 %}{{ q }}{% endfor %}{{ q }}",
     "221"},
    {"{% macro m(a, b=2, c='x') %}<{{ a }}{{ b }}{{ c }}>{% endmacro %}{{ m(1) }}{{ m(1, c=3) }}{{ m(b=1, a='z') }}{{ m('q')|length "
     "}}{{ m() }}",
     "<12x><123><z1x>5<2x>"},
    {"{% macro f(n) %}{{ n }}{% if n > 0 %}{{ f(n - 1) }}{% endif %}{% endmacro %}{{ f(5) }}",
     "543210"},
    {"{% macro g() %}{{ late }}{% endmacro %}{% set late = 'L' %}{{ g() }}",
     "L"},
    {"{% set cap %}a{{ n }}b{% endset %}[{{ cap }}]{% set cap2 | upper | trim %} xy {% endset %}[{{ cap2 }}]",
     "[a5b][XY]"},
    {"{{ 'x' if n > 9 }}|{{ 'x' if n > 1 else 'y' if n > 2 else 'z' }}|{{ undefinedvar }}|{{ undefinedvar is defined }}|{{ "
     "undefinedvar|default('dd') }}|{{ e|default('dd', true) }}|{{ e or 'or' }}|{{ n and 'and' }}",
     "|x||False|dd|dd|or|and"},
    {"{{ 'a,b,c'.split(',') }} {{ csv.split(',', 1) }} {{ csv.rsplit(',', 1) }} {{ w.split() }} {{ w.split(None, 1) }} {{ "
     "w.rsplit(None, 1) }} {{ ''.split() }} {{ ''.split(',') }} {{ 'a\\nb\\r\\nc\\n'.splitlines() }}",
     "['a', 'b', 'c'] ['a', 'b,,c'] ['a,b,', 'c'] ['a', 'b', 'c', 'd'] ['a', 'b c\\td'] ['a  b c', 'd'] [] [''] ['a', 'b', 'c']"},
    {"{{ 'abc'.startswith('ab') }} {{ 'abc'.endswith(('x','c')) }} {{ 'abcabc'.replace('b','X') }} {{ 'abcabc'.replace('b','X',1) }} {{ "
     "'abc'|replace('','-') }} {{ 'aXbX'.count('X') }} {{ 'héé'.find('é') }} {{ 'abc'.find('z') }} {{ 'hé é'.rfind('é') }}",
     "True True aXcaXc aXcabc -a-b-c- 2 1 -1 3"},
    {"{{ ', '.join(['a','b']) }} {{ l|join('-') }} {{ msgs|join('|', attribute='role') }} {{ ['a','b']|join }}",
     "a, b 3-1-2 user|assistant|user ab"},
    {"{{ msgs|map(attribute='role')|list }} {{ ['a','b']|map('upper')|join(',') }} {{ "
     "msgs|selectattr('role','equalto','user')|list|length }} {{ msgs|selectattr('role','==','user')|map(attribute='content')|list if "
     "false else 1 }} {{ msgs|rejectattr('role','equalto','user')|map(attribute='content')|list }} {{ [0,1,2,'']|select|list }} {{ "
     "[1,2,3]|select('odd')|list }} {{ [1,2,3]|reject('odd')|list }} {{ [1,z,2]|reject('none')|list }}",
     "['user', 'assistant', 'user'] A,B 2 1 ['c'] [1, 2] [1, 3] [2] [1, 2]"},
    {"{{ l|sort }} {{ l|sort(reverse=true) }} {{ ['b','A','c']|sort }} {{ ['b','A','c']|sort(case_sensitive=true) }} {{ "
     "msgs|sort(attribute='role')|map(attribute='content')|list }} {{ [1,1,2,'a','A']|unique|list }} {{ l|sum }} {{ l|min }} {{ l|max "
     "}} {{ l|first }} {{ l|last }} {{ []|first }} {{ l|reverse|list }} {{ 'abc'|reverse }}",
     "[1, 2, 3] [3, 2, 1] ['A', 'b', 'c'] ['A', 'b', 'c'] ['c', 'A b', 'D'] [1, 2, 'a'] 6 1 3 3 2  [2, 1, 3] cba"},
    {"{% for k, v in {'b':2,'a':1}|dictsort %}{{ k }}{{ v }}{% endfor %} {{ {'b':1,'a':2}|dictsort(by='value')|map('first')|join }} {{ "
     "{'b':1,'a':2}|dictsort(reverse=true)|map('first')|join }} {{ {'b':1}|items|first|first }} {{ d.keys()|list }} {{ d.values()|list "
     "}} {{ d.get('a') }} {{ d.get('q') }} {{ d.get('q', 7) }}",
     "a1b2 ba ba b ['a', 'b', 'items'] [1, [1, 2, {'c': None}], 'x'] 1 None 7"},
    {"{{ 'hello world'|capitalize }} {{ 'hELLO wORLD'|title }} {{ 'hELLO wORLD'.title() }} {{ \"they're bill's\"|title }} {{ "
     "'ABC'|lower }}",
     "Hello world Hello World Hello World They're Bill's abc"},
    {"{{ 'a\\nb\\n\\nc'|indent(2) }}|{{ 'a\\nb'|indent(2, first=true) }}|{{ 'a\\n\\nb'|indent(1, blank=true) }}|{{ 'a\\nb\\n'|indent }}|",
     "a\n  b\n\n  c|  a\n  b|a\n \n b|a\n    b\n|"},
    {"{{ '5'|int + 1 }} {{ '5.7'|int }} {{ 'x'|int }} {{ 'x'|int(3) }} {{ 3.9|int }} {{ '2.5'|float }} {{ 3|float }} {{ 5|string + 'a' "
     "}} {{ z|string }} {{ t|string }}",
     "6 5 0 3 3 2.5 3.0 5a None True"},
    {"{{ 1.0 }} {{ 0.1 }} {{ 100000.0 }} {{ 123456789012345678.0 }} {{ 0.00001 }} {{ 0.0001 }} {{ 1/3 }}  {{ 3.0*1 }}",
     "1.0 0.1 100000.0 1.2345678901234568e+17 1e-05 0.0001 0.3333333333333333  3.0"},
    {"{{ n is number }} {{ s is string }} {{ l is sequence }} {{ d is mapping }} {{ d is iterable }} {{ l is iterable }} {{ s is "
     "iterable }} {{ z is none }} {{ z is not none }} {{ t is true }} {{ t is boolean }} {{ 1 is boolean }} {{ n is odd }} {{ n is even "
     "}} {{ n is divisibleby 5 }} {{ n is divisibleby(3) }} {{ f is float }} {{ n is integer }} {{ n is in [5] }} {{ n is eq 5 }} {{ n "
     "is ne 5 }} {{ n is gt 4 }} {{ t is sameas true }} {{ raise_exception is defined }} {{ strftime_now is defined }} {{ z is sequence "
     "}} {{ d is sequence }} {{ undefinedvar is iterable }} {{ undefinedvar is string }}",
     "True True True True True True True True False True True False True False True False True True True True False True True True True "
     "False True True False"},
    {"{{ l[0] }} {{ l[-1] }} {{ l[9] }} {{ l[1:] }} {{ l[:-1] }} {{ l[::2] }} {{ l[::-1] }} {{ l[5:] }} {{ l[-1:0:-1] }} {{ "
     "'abcdef'[1:-1:2] }} {{ 'abcdef'[4:1:-1] }} {{ msgs[0]['role'] }} {{ msgs[0].role }} {{ msgs.0.role }} {{ d['b'][2].c }} {{ d.zz "
     "}} {{ d['items'] }} {{ u[0] }} {{ u[1] }}",
     "3 2  [1, 2] [3, 1] [3, 2] [2, 1, 3] [] [2, 1] bd edc user user user None  x h é"},
    {"{{ 'a' ~ 1 ~ none ~ true ~ 1.5 ~ [1] }} {{ 'ab' * 3 }} {{ 'con' 'cat' }} {{ \"\\u00e9\\x41\\t|\\\\n|\\q\" }}",
     "a1NoneTrue1.5[1] ababab concat éA\t|\\n|\\q"},
    {"{% for i in range(10) %}{% if i == 2 %}{% continue %}{% endif %}{% if i == 5 %}{% break %}{% endif %}{{ i }}{% endfor %} {{ "
     "range(3)|list }} {{ range(5,0,-2)|list }} {{ range(1,3)|list }}",
     "0134 [0, 1, 2] [5, 3, 1] [1, 2]"},
    {"{{ dict(a=1, b='x') }} {{ dict(a=1).a }} {{ {'a':1}=={'a':1.0} }} {{ [1,[2]]==[1,[2]] }} {{ none == none }} {{ undefinedvar == "
     "none }} {{ 'a' != 'b' }}",
     "{'a': 1, 'b': 'x'} 1 True True True False True"},
    {"{% for i in [1,2] %}{% for j in ['a','b'] %}{{ loop.index }}{{ i }}{{ j }}{{ loop.cycle('x','y') }} {% endfor %}{% endfor %}",
     "11ax 21by 12ax 22by "},
    {"{% set a, b = 1, 'two' %}{{ a }}{{ b }} {% set c = 1, 2 %}{{ c|list }} {% set (x, y) = (3, 4) %}{{ x*y }}",
     "1two [1, 2] 12"},
    {"{% generation %}{% set hidden = 1 %}gen{% endgeneration %}{{ hidden }}",
     "gen"},
    {"{{ none.foo }} {{ none['foo'] }}",
     " "},
    {"{{ undefinedvar|length }} {{ undefinedvar|list }} {{ undefinedvar|trim }}. {{ undefinedvar|upper }} {{ undefinedvar|join(',') }} "
     "{{ undefinedvar|items|list }}",
     "0 [] .   []"},
    {"{{ none|trim }} {{ 5|trim }} {{ 5|upper }} {{ none|upper }}",
     "None 5 5 NONE"},
    {"{{ (n > 3) and (n < 9) }} {{ not (n > 3) }} {{ not n > 3 }} {{ not not n }} {{ n is defined and n is not none }} {{ (1, 2, 3)[1] "
     "}} {{ [] is defined }} {{ () | list }} {{ {} }} {{ {'a': {}} }}",
     "True False False True True 2 True [] {} {'a': {}}"},
    {"{{ {'a': {'b': 1}}['a']['b'] }} {{ [[1, 2], [3]][0][1] }} {{ ('a', 'b')|join }} {{ (msgs|first).content }} {{ "
     "msgs[-1]['content']|lower }} {{ \"a\" if true }}{{ 'a%sb' }} {{ '{{' }} {{ '%}' }}",
     "1 2 ab A b d aa%sb {{ %}"},
    {"{% set content = '<think>\\nabc\\n</think>\\n\\nfinal' %}{{ "
     "content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') }}|{{ content.split('</think>')[-1].lstrip('\\n') }}",
     "abc|final"},
    {"{{ s | trim | length }} {{ s|trim|length > 3 }} {{ l|length - 1 }} {{ (l|length - 1) - 1 }} {{ 1 - 1|abs }} {{ -1|abs }} {{ - 1 "
     "}} {{ +1 }} {{ 3 -1 }} {{ 2 - -1 }}",
     "12 True 2 1 0 1 -1 1 2 3"},
    {"{{ d.b.0 }} {{ d.b[1] }} {{ d['b']|length }} {{ d|length }} {{ d.b[-1]['c'] is none }} {{ d.a is defined }} {{ d.zzz is defined "
     "}} {{ d.zzz is not defined }} {{ 'zzz' in d }} {{ d.b is string }} ",
     "1 2 3 3 True True False True False False "},
    {"{% if d.zzz %}a{% elif not d.zzz %}b{% endif %} {% if l and s %}c{% endif %} {% if d.zzz is defined and d.zzz.x %}no{% endif %}",
     "b c "},
    {"{{ 'abc'.isdigit() }} {{ '123'.isdigit() }} {{ 'abc'.isalpha() }} {{ ' '.isspace() }} {{ 'xay'.strip('xy') }} {{ "
     "'prefix-a'.removeprefix('prefix-') }} {{ 'a.txt'.removesuffix('.txt') }} {{ '\\u3000x\\u00a0'|trim }}|",
     "False True True True a a a x|"},
    {"{{ 'x' * 0 }}|{{ [1] + [2, 3] }}|{{ 10000000000 * 10 }}",
     "|[1, 2, 3]|100000000000"},
    {"{%- if n == 5 -%}   five   {%- elif n == 6 -%} six {%- else -%} other {%- endif -%}  tail\n  {% if true %}\n  indented\n  {% "
     "endif %}\nafter\n{# comment #}\nx {# c #} y\n   {#- strip -#}   z\n{{- 'no space' -}}   next\nline {%+ if true %}keep{% endif "
     "+%}\nend\n",
     "fivetail\n  indented\nafter\nx  yzno spacenext\nline keep\nend"},
    {"a\n    {%- for x in l %}\n    {{ x }}\n    {%- endfor %}\nb\n\n",
     "a    3    1    2b\n"},
    {"  {% set x = 1 %}  \n  {{ x }}  \n\t{% if x %}y{% endif %}\n",
     "  \n  1  \ny"},
};
// Fail in Jinja, and must fail here.
constexpr const char* kFailures[] = {
    "{{ 1234567|append('x') }}", "{{ s|append('x') }}", "{{ [1234567]|map('append', 1)|list }}", "{{ 1234567|cycle('x') }}", "{{ l|append(1) }}",
    "{{ raise_exception('boom') }}",
    "{{ undefinedvar.x }}",
    "{{ undefinedvar['x'] }}",
    "{{ undefinedvar + 'a' }}",
    "{{ 'a' + 1 }}",
    "{{ 'a' + none }}",
    "{{ 1/0 }}",
    "{{ 5|length }}",
    "{{ none|length }}",
    "{{ undefinedvar|tojson }}",
    "{{ none.strip() }}",
    "{{ l.strip() }}",
    "{{ s.nosuch() }}",
    "{{ x|nosuch }}",
    "{{ x is nosuch }}",
    "{% nosuch %}",
    "{% if %}",
    "{{ 'unterminated }}",
    "{{ foo( }}",
    "{% for x in 5 %}{% endfor %}",
    "{% for x in none %}{% endfor %}",
    "{% for a, b in [1] %}{% endfor %}",
    "{{ 'x' in none }}",
    "{{ 1 in 'abc' }}",
    "{{ 1 < 'a' }}",
    "{{ none < 1 }}",
    "{% set q.x = 1 %}",
    "{{ m(1) }}",
    "{% if true %}unclosed",
    "{% endif %}",
    "{% raw_not_tag",
    "{{ '{'.format() }}",
    "{{ '}'.format(1) }}",
    "{{ '{}'.format() }}",
    "{{ 'a{'.format(1) }}",
    "{{ '{}}'.format(1) }}",
    "{{ '{}{'.format(1) }}",
    "{{ '{a{}'.format(1, a=2) }}",
    "{{ '{{}}{a}{0}{:>5}'.format(1, a=2) }}", // could be done, but no template does it
    "{{ 5.format(1) }}",
    "{{ '{}'|format(1) }}", // another function in Jinja2, which is not there
    "{% filter %}a{% endfilter %}",
    "{% filter |trim %}a{% endfilter %}",
    "{% filter nosuch %}a{% endfilter %}",
    "{% filter trim %}a",
};

Value parsed(Arena& arena, std::string_view json) {
    Value v;
    std::string err;
    CHECK(parse_json(arena, json, v, err));
    return v;
}

void expect(const char* what, const std::string& got, const std::string& want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s\n  want: %s\n  got:  %s\n", what, want.c_str(), got.c_str());
        std::exit(1);
    }
}

void test_language() {
    for (const auto& c : kCases) {
        Arena arena;
        std::string out;
        std::string err;
        const bool ok = render_template(arena, c[0], parsed(arena, kGlobals), 0, out, err);
        expect(c[0], ok ? out : "error: " + err, c[1]);
    }
    for (const char* source : kFailures) {
        Arena arena;
        std::string out;
        std::string err;
        if (render_template(arena, source, parsed(arena, kGlobals), 0, out, err) || err.empty()) {
            std::fprintf(stderr, "FAIL %s should not render, gave %s\n", source, out.c_str());
            std::exit(1);
        }
    }
    Arena arena;
    std::string out;
    std::string err;
    CHECK(!render_template(arena, "a\nb\n{{ 1 / 0 }}", make_list(arena, Type::Dict), 0, out, err));
    CHECK(err.find("line 3") != err.npos);
    out.clear();
    CHECK(render_template(arena, "{{ strftime_now('%Y') }}", make_list(arena, Type::Dict), 40 * 366 * 86400, out, err));
    CHECK(out == "2010");
}

std::string repeat(const std::string& s, int n) {
    std::string r;
    for (int i = 0; i < n; ++i) {
        r += s;
    }
    return r;
}

std::string numbered(const std::string& s, int n) {
    std::string r;
    for (int i = 0; i < n; ++i) {
        const size_t at = s.find('#');
        r += s.substr(0, at) + std::to_string(i) + s.substr(at + 1);
    }
    return r;
}

// Searching for long strings takes another path than for short ones.
void test_long_strings() {
    const std::string x = repeat("x", 40);
    const std::string source = "{% set x = 'x' * 40 %}{% set s = 'a' + x + 'yb' + x + x + 'yc' %}{% set p = x + 'y' %}"
                               "{{ s.find(p) }} {{ s.rfind(p) }} {{ s.find(p + 'z') }} {{ s.rfind('z' + p) }} {{ s.count(p) }} {{ p in s }} "
                               "{{ s.split(p) }} {{ s.rsplit(p, 1) }} {{ s.replace(p, '-') }} {{ s.count(x) }}";
    const std::string expected = "1 83 -1 -1 2 True ['a', 'b" + x + "', 'c'] ['a" + x + "yb" + x + "', 'c'] a-b" + x + "-c 3";
    Arena arena;
    std::string out;
    std::string err;
    CHECK(render_template(arena, source, make_list(arena, Type::Dict), 0, out, err));
    CHECK(out == expected);
}

// Each must end with an error, in bounded time and memory.
const std::string kLong = "{% set a = 'a' * 1000000 %}{% set b = 'a' * 500000 + 'b' %}";

void test_limits() {
    const std::string hostile[] = {
        repeat("(", 100000),
        repeat("[", 100000) + repeat("]", 100000),
        "{{ " + repeat("[", 100000) + repeat("]", 100000) + " }}",
        "{{ " + repeat("(", 100000) + "1" + repeat(")", 100000) + " }}",
        "{{ " + repeat("not ", 100000) + "1 }}",
        "{{ " + repeat("-", 100000) + "1 }}",
        repeat("{% if 1 %}", 100000) + repeat("{% endif %}", 100000),
        "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}",
        "{% macro m() %}{{ m() }}{{ m() }}{% endmacro %}{{ m() }}",
        "{{ range(999999999999) }}",
        repeat("{% filter trim %}", 100000) + repeat("{% endfilter %}", 100000),
        "{% macro m() %}{% filter trim %}{{ m() }}{% endfilter %}{% endmacro %}{{ m() }}",
        kLong + "{% for i in range(999999) %}{% set x = '{}{}'.format(a, b)|length %}{% endfor %}",
        "{% set a = '{{' * 100000 %}{% for i in range(999999) %}{% set x = a.format()|length %}{% endfor %}",
        "{% set ns = namespace(x='{}{}') %}{% for a in range(100) %}{% set ns.x = ns.x.format(ns.x, ns.x) %}{% endfor %}",
        "{{ 'aaaaaaaaaaaaaaaa' * 999999999999 }}",
        "{% set ns = namespace(x='aaaaaaaaaaaaaaaa') %}{% for a in range(100) %}{% set ns.x = ns.x + ns.x %}{% endfor %}",
        "{% set ns = namespace(x=[1]) %}{% for a in range(100) %}{% set ns.x = ns.x + ns.x %}{% endfor %}",
        "{% set ns = namespace(x=[1]) %}{% for a in range(1000) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x }}",
        "{% set ns = namespace() %}{% set ns.x = ns %}{{ ns|tojson }}",
        "{% set ns = namespace() %}{% set ns.x = [ns] %}{{ ns.x == ns.x }}{{ ns.x }}",
        "{% for a in range(100000) %}{{ 'aaaaaaaaaaaaaaaa' * 1000 }}{% endfor %}",
    };
    // Work inside of one operation counts as well.
    const std::string heavy[] = {
        kLong + "{% for i in range(9999) %}{{ a.find(b) }}{% endfor %}",
        kLong + "{% for i in range(9999) %}{{ b in a }}{% endfor %}",
        kLong + "{% for i in range(9999) %}{{ a.split(b)|length }}{% endfor %}",
        kLong + "{% for i in range(9999) %}{{ a.replace(b, '')|length }}{% endfor %}",
        kLong + "{% for i in range(9999) %}{{ a.rfind('b' + a) }}{% endfor %}",
        kLong + "{% for i in range(9999) %}{{ a.strip('b' * 1000000 + 'a') }}{% endfor %}",
        kLong + "{% for i in range(999999) %}{% set x = a|length %}{% endfor %}",
        kLong + "{% for i in range(999999) %}{% set x = a|int %}{% endfor %}",
        kLong + "{% set ns = namespace(l=[a + 'b']) %}{% for i in range(16) %}{% set ns.l = ns.l + ns.l %}{% endfor %}{% for i in range(9999) %}{{ (a + 'c').startswith(ns.l) }}{% endfor %}",
        numbered("{% set v#=1 %}", 12000) + "{% for i in range(999999) %}{{ w }}{% endfor %}",
        "{% set d = {" + numbered("'#':1,", 9000) + "} %}{% for i in range(999999) %}{{ d.w }}{% endfor %}",
        "{% set d = {" + numbered("'#':1,", 9000) + "} %}{% for i in range(99) %}{% set e = dict(d) %}{% endfor %}",
    };
    std::string err;
    const auto seconds = [&](const std::string& source, bool plain_text = false) { // of the processor, until it is refused
        const std::clock_t start = std::clock();
        Arena arena;
        std::string out;
        err.clear();
        CHECK(render_template(arena, source, make_list(arena, Type::Dict), 0, out, err) == plain_text);
        return static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;
    };
    // Compared with a loop that does next to nothing, so that slow machines and sanitizers need no limits of their own.
    const double most = 1.0 + 60.0 * seconds("{% for i in range(999999) %}" + repeat("{% set x = 1 %}", 30) + "{% endfor %}");
    CHECK(err.find("too long") != err.npos);
    for (const std::string& source : hostile) {
        CHECK(seconds(source, source[0] != '{') < most);
    }
    for (const std::string& source : heavy) {
        const double t = seconds(source);
        if (t > most || err.find("takes too long") == err.npos) {
            std::fprintf(stderr, "FAIL ...%s: %s after %.1f s\n", source.substr(source.size() - 60).c_str(), err.c_str(), t);
            std::exit(1);
        }
    }
    // Text that is being put together may not outgrow the arena either.
    for (const char* source : {"{{ range(1000)|join('a' * 1000000) }}", "{{ ('a' * 1000)|replace('a', 'a' * 1000000) }}", "{{ ('\na' * 1000000)|indent(1000) }}",
                               "{% set s = 'aaaaaaaaaaaaaaaaaaaa' * 1000000 %}{{ '{}{}{}'.format(s, s, s) }}"}) {
        Arena arena;
        std::string out;
        CHECK(!render_template(arena, source, make_list(arena, Type::Dict), 0, out, err));
        CHECK(err.find("memory") != err.npos);
    }
}

} // namespace

int main() {
    test_language();
    test_long_strings();
    test_limits();
    std::printf("template language tests passed\n");
    return 0;
}
