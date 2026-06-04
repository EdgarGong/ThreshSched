import sglang as sgl

character_regex = (
    r"""\{\n"""
    + r"""  "name": "[^"]{1,32}",\n"""
    + r"""  "house": "(Gryffindor|Hufflepuff|Ravenclaw|Slytherin)",\n"""
    + r"""  "blood_status": "(pure-blood|half-blood|muggle)",\n"""
    + r"""  "occupation": "(student|teacher|auror|ministry|death eater|order member)",\n"""
    + r"""  "wand": \{\n"""
    + r"""    "material": "[^"]{1,32}",\n"""
    + r"""    "core": "[^"]{1,32}",\n"""
    + r"""    "length": [0-9]{1,2}\.[0-9]{0,2}\n"""
    + r"""    \},\n"""
    + r"""  "status": "(alive|dead)",\n"""
    + r"""  "patronus": "[^"]{1,32}",\n"""
    + r"""  "boggart": "[^"]{1,32}"\n"""
    + r"""\}"""
)


@sgl.function
def character_gen(s, name):
    s += name + " is a character from the Harry Potter novels. Please fill in the following information about this character."
    s += """\
Here is an example
{
    "name": "Harry Potter",
    "house": "Gryffindor",
    "blood_status": "half-blood",
    "occupation": "student",
    "wand": {
        "material": "holly wood",
        "core": "phoenix tail feather",
        "length": 11.0
    },
    "status": "status",
    "patronus": "stag",
    "boggart": "dementor"
}
"""
    s += f"Now please fill in the information for {name} information:\n"
    s += sgl.gen("json_output", max_tokens=256, regex=character_regex)


def main():
    backend = sgl.RuntimeEndpoint("http://localhost:30000")
    sgl.set_default_backend(backend)
    ret = character_gen.run(name="Hermione Granger", temperature=0)
    print(ret.text())


if __name__ == "__main__":
    main()
