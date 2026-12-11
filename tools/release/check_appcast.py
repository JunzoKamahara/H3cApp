#!/usr/bin/env python3
"""Check H3cApp's release policy before signing a stable Sparkle appcast."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Optional
from xml.dom import Node, minidom
from xml.parsers.expat import ExpatError


SPARKLE = "http://www.andymatuschak.org/xml-namespaces/sparkle"
H3C = "https://junzokamahara.github.io/H3cApp/xmlns/updates/1"
XML_LANG = "http://www.w3.org/XML/1998/namespace"
LEVELS = {"normal", "important", "security"}


class PolicyError(ValueError):
    pass


def elements(parent, namespace, name):
    return [child for child in parent.childNodes
            if child.nodeType == Node.ELEMENT_NODE
            and child.namespaceURI == namespace and child.localName == name]


def value(element):
    if any(child.nodeType == Node.ELEMENT_NODE for child in element.childNodes):
        raise PolicyError(f"{element.tagName}: expected text")
    return "".join(child.data for child in element.childNodes
                   if child.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE)).strip()


def field(item, namespace, name, *, optional=False):
    nodes = elements(item, namespace, name)
    if optional and not nodes:
        return None
    if len(nodes) != 1:
        raise PolicyError(f"expected one {name}, found {len(nodes)}")
    result = value(nodes[0])
    if not result:
        raise PolicyError(f"{name} is empty")
    return result


def build_number(text):
    if not re.fullmatch(r"(0|[1-9][0-9]{0,19})", text) or int(text) > 2**64 - 1:
        raise PolicyError(f"invalid unsigned build number: {text!r}")
    return int(text)


@dataclass(frozen=True)
class Release:
    build: int
    version: str
    severity: str
    fixed: Optional[int]
    summaries: tuple
    enclosure: tuple

    def level_for(self, installed):
        if installed >= self.build:
            raise PolicyError("candidate must be newer than the installed build")
        if self.fixed is not None and installed < self.fixed:
            return "security"
        return self.severity


def read_item(item):
    build = build_number(field(item, SPARKLE, "version"))
    version = field(item, SPARKLE, "shortVersionString")
    for node in item.getElementsByTagName("*"):
        if node.prefix == "sparkle" and node.namespaceURI != SPARKLE:
            raise PolicyError("incorrect namespace for sparkle prefix")
        if node.namespaceURI == H3C and node.prefix != "h3c":
            raise PolicyError("H3cApp extension requires the h3c prefix")
        if node.namespaceURI == H3C and node.parentNode is not item:
            raise PolicyError(f"{node.tagName} must be a direct child of item")
        if node.prefix == "h3c" and node.namespaceURI != H3C:
            raise PolicyError("incorrect namespace for h3c prefix")
        if node.namespaceURI == H3C and node.localName not in (
                "severity", "securityFixedInBuild", "securitySummary"):
            raise PolicyError(f"unknown H3cApp field: {node.localName}")
        if node.namespaceURI == SPARKLE and node.localName in (
                "criticalUpdate", "minimumAutoupdateVersion", "ignoreSkippedUpgradesBelowVersion"):
            raise PolicyError(f"{node.localName} conflicts with per-build skipping")

    severity = field(item, H3C, "severity")
    if severity not in LEVELS:
        raise PolicyError(f"unknown severity: {severity!r}")
    raw_fixed = field(item, H3C, "securityFixedInBuild", optional=True)
    fixed = build_number(raw_fixed) if raw_fixed is not None else None
    if fixed is not None and fixed > build:
        raise PolicyError("securityFixedInBuild is newer than the candidate")
    if severity == "security" and fixed != build:
        raise PolicyError("security release must identify its own fix build")
    if severity != "security" and fixed == build:
        raise PolicyError("a new fix at this build requires security severity")

    summaries = {}
    for node in elements(item, H3C, "securitySummary"):
        lang = node.getAttributeNS(XML_LANG, "lang")
        summary = value(node)
        if not lang or lang in summaries or not summary:
            raise PolicyError("securitySummary needs unique xml:lang and nonempty text")
        summaries[lang] = summary
    if fixed is not None and not {"ja", "en"} <= summaries.keys():
        raise PolicyError("a fix boundary requires ja and en securitySummary")
    if fixed is None and summaries:
        raise PolicyError("securitySummary without a fix boundary")

    enclosures = elements(item, None, "enclosure")
    if len(enclosures) != 1:
        raise PolicyError("expected one full enclosure")
    enclosure = enclosures[0]
    identity = (enclosure.getAttribute("url"), enclosure.getAttribute("length"),
                enclosure.getAttributeNS(SPARKLE, "edSignature"))
    if not all(x.strip() for x in identity):
        raise PolicyError("enclosure requires url, length and edSignature")
    return Release(build, version, severity, fixed, tuple(sorted(summaries.items())), identity)


def read_feed(path):
    try:
        with minidom.parse(str(path)) as doc:
            root = doc.documentElement
            channels = elements(root, None, "channel")
            if root.tagName != "rss" or root.namespaceURI or len(channels) != 1:
                raise PolicyError("expected rss/channel")
            releases = {}
            for index, item in enumerate(elements(channels[0], None, "item"), 1):
                try:
                    release = read_item(item)
                    if release.build in releases:
                        raise PolicyError(f"duplicate build {release.build}")
                    releases[release.build] = release
                except PolicyError as exc:
                    raise PolicyError(f"item {index}: {exc}") from exc
            if not releases:
                raise PolicyError("no release items")
            return releases
    except (PolicyError, OSError, ExpatError) as exc:
        raise PolicyError(f"{path}: {exc}") from exc


def check_history(releases):
    """The oldest retained item may inherit a fix from a pruned item."""
    ordered = sorted(releases.values(), key=lambda item: item.build)
    last_fixed = ordered[0].fixed
    for item in ordered[1:]:
        if item.severity == "security":
            last_fixed = item.build
        if item.fixed != last_fixed:
            raise PolicyError(f"build {item.build}: expected fix boundary {last_fixed}, got {item.fixed}")


def validate(candidate, previous=None):
    if previous:
        latest = max(previous)
        if max(candidate) < latest:
            raise PolicyError(f"feed rolls back from {latest} to {max(candidate)}")
        for build, item in candidate.items():
            if build <= latest and previous.get(build) != item:
                raise PolicyError(f"build {build}: published identity or policy changed, or old build reintroduced")
        # The previous publication is the trusted checkpoint. Older security
        # items can have been pruned, even when some older normal items remain.
        subsequent = {build: item for build, item in candidate.items() if build > latest}
        check_history({latest: previous[latest], **subsequent})
    else:
        check_history(candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--initial", action="store_true", help="first publication only")
    mode.add_argument("--previous", type=Path, help="trusted last-published stable feed")
    parser.add_argument("--installed-build", type=build_number,
                        help="also show the reference level for the newest item")
    args = parser.parse_args()
    try:
        candidate = read_feed(args.candidate)
        previous = read_feed(args.previous) if args.previous else None
        validate(candidate, previous)
        latest = candidate[max(candidate)]
        if args.installed_build is not None:
            if args.installed_build < latest.build:
                print(f"build {args.installed_build} -> {latest.build}: {latest.level_for(args.installed_build)}")
            else:
                print(f"no newer build than {args.installed_build}")
    except PolicyError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"policy OK: {len(candidate)} items, newest build {latest.build}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
