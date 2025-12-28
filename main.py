from __future__ import annotations
import csv
from dataclasses import dataclass
import logging
import sys
from typing import Any, Optional, Sequence, TypeVar, List, Dict, Iterable, Set


FACTS_PATH = "assets/facts.csv"
RULES_PATH = "assets/rules.csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
T = TypeVar('T')


class IPrettyClass():
    """Класс с улучшенным представлением для отладки."""
    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        logging.debug(f"<{cls.__name__} object created at {id(instance):#x}>")
        return instance

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.__dict__.items()}, id={id(self):#x})"


class Node[T](IPrettyClass):
    """Узел дерева, содержащий значение и ссылки на родителей и детей."""
    def __init__(self, value: T) -> None:
        self.value = value
        self.childrens: List[Node[T]] = []


class Tree[T](IPrettyClass): # Будет использоваться в цепочках вывода
    """Дерево узлов."""
    def __init__(self, root: Node[T]) -> None:
        self.root = root

    def iter_nodes_preorder(self) -> Iterable[tuple[Node[T], int]]:
        stack: list[tuple[Node[T], int]] = [(self.root, 0)]
        while stack:
            node, depth = stack.pop()
            yield node, depth
            for child in reversed(node.childrens):
                stack.append((child, depth + 1))

    def max_depth(self) -> int:
        max_depth = 0
        for _, depth in self.iter_nodes_preorder():
            max_depth = max(max_depth, depth)
        return max_depth


@dataclass(frozen=True)
class FactDerivation(IPrettyClass):
    fact: Fact
    depth: int
    confidence: float
    derived_by_rule: Optional[int] = None
    proven: bool = True


@dataclass(unsafe_hash=True)
class Fact(IPrettyClass):
    """Факт с идентификатором, значением, категорией и необязательной уверенностью."""
    id: int
    value: str
    category: Optional[str] = None
    confidence: Optional[float] = None


@dataclass(unsafe_hash=True)
class Rule(IPrettyClass):
    """Правило с идентификатором, предпосылками, заключением и необязательной уверенностью."""
    id: int
    premise: List[int]
    conclusion: int
    confidence: Optional[float] = None


class ExpertSystem(IPrettyClass):
    """Экспертная система, содержащая факты и правила."""
    def __init__(self) -> None:
        self.facts: Dict[int, Node[Fact]] = {}
        self.rules: Dict[int, Node[Rule]] = {}

    def __str__(self) -> str:
        return f"ExpertSystem(facts={len(self.facts)}, rules={len(self.rules)})"

    def add_fact(self, fact: Fact) -> Node[Fact]:
        """
        Добавляет факт в систему, если он еще не существует.
        
        :param fact: Факт для добавления
        :type fact: Fact
        :return: Узел, содержащий добавленный или существующий факт
        :rtype: Node[Fact]
        """
        existing = self.facts.get(fact.id)
        if existing is not None:
            if fact.value and fact.value != existing.value.value:
                existing.value.value = fact.value
            if fact.confidence is not None:
                existing.value.confidence = fact.confidence
            return existing

        node = Node(fact)
        self.facts[fact.id] = node
        return node

    def add_rule(self, rule: Rule) -> Node[Rule]:
        """
        Добавляет правило в систему, если оно еще не существует.

        :param rule: Правило для добавления
        :type rule: Rule
        :return: Узел, содержащий добавленное или существующее правило
        :rtype: Node[Rule]
        """
        existing = self.rules.get(rule.id)
        if existing is not None:
            existing.value = rule
            return existing

        node = Node(rule)
        self.rules[rule.id] = node
        return node

    @staticmethod
    def _iter_csv_rows(path: str) -> Iterable[list[str]]:
        with open(path, 'r', newline='', encoding='utf-8') as file:
            sample = file.read(2048)
            file.seek(0)

            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel

            reader = csv.reader(file, dialect)
            for row in reader:
                trimmed = [cell.strip() for cell in row]
                if not trimmed or all(cell == '' for cell in trimmed):
                    continue
                if trimmed[0].startswith('#'):
                    continue
                yield trimmed

    @staticmethod
    def _looks_like_header(row: list[str]) -> bool:
        if not row:
            return False
        first = row[0].strip().lower()
        return first in {"id", "fact_id", "rule_id"}

    @staticmethod
    def _parse_confidence(raw: str) -> Optional[float]:
        if raw is None:
            return None
        s = raw.strip()
        if s == '':
            return None
        s = s.replace(',', '.')
        return float(s)

    @staticmethod
    def _parse_premise(raw: str) -> List[int]:
        s = (raw or '').strip()
        if s == '':
            return []
        parts = [p.strip() for p in s.replace('|', ';').replace(',', ';').split(';')]
        return [int(p) for p in parts if p]

    def load_facts(self, path: str = FACTS_PATH) -> None:
        """
        Загрузка фактов из CSV файла.
        
        :param path: Путь к CSV файлу с фактами
        :type path: str
        """
        logging.info(f"Loading facts from {path}")

        rows = list(self._iter_csv_rows(path))
        if rows and self._looks_like_header(rows[0]):
            rows = rows[1:]

        for row in rows:
            logging.debug(f"Read fact row: {row}")
            if len(row) < 2:
                raise ValueError(f"Invalid fact row (expected at least 2 columns: id,value): {row}")

            fact_id = int(row[0])
            value = row[1]
            category = row[2] if len(row) >= 3 else None
            confidence = self._parse_confidence(row[3]) if len(row) >= 4 else None
            self.add_fact(Fact(id=fact_id, value=value, category=category, confidence=confidence))
    
    def load_rules(self, path: str = RULES_PATH) -> None:
        """
        Загрузка правил из CSV файла.

        :param path: Путь к CSV файлу с правилами
        :type path: str
        """
        logging.info(f"Loading rules from {path}")

        rows = list(self._iter_csv_rows(path))
        if rows and self._looks_like_header(rows[0]):
            rows = rows[1:]

        for row in rows:
            logging.debug(f"Read rule row: {row}")
            if len(row) < 3:
                raise ValueError(
                    f"Invalid rule row (expected at least 3 columns: id,premise,conclusion): {row}"
                )

            rule_id = int(row[0])
            premise = self._parse_premise(row[1])
            conclusion = int(row[2])
            confidence = self._parse_confidence(row[3]) if len(row) >= 4 else None
            self.add_rule(Rule(id=rule_id, premise=premise, conclusion=conclusion, confidence=confidence))

    def _get_fact_value(self, fact_id: int) -> str:
        fact_node = self.facts.get(fact_id)
        if fact_node is None:
            return f"<Неизвестный факт #{fact_id}>"
        return fact_node.value.value

    def _build_explanation_subtree(
        self,
        fact_id: int,
        *,
        fact_confidence: Dict[int, float],
        fact_depth: Dict[int, int],
        fact_derivation: Dict[int, tuple[int, List[int]]],
        visiting: Set[int],
    ) -> Node[FactDerivation]:
        if fact_id in visiting:
            cycle_fact = Fact(id=fact_id, value=self._get_fact_value(fact_id), confidence=fact_confidence.get(fact_id, 0.0))
            return Node(FactDerivation(fact=cycle_fact, depth=fact_depth.get(fact_id, 0), confidence=fact_confidence.get(fact_id, 0.0), derived_by_rule=None, proven=False))

        visiting.add(fact_id)

        current_fact = Fact(
            id=fact_id,
            value=self._get_fact_value(fact_id),
            confidence=fact_confidence.get(fact_id, 0.0),
        )
        node = Node(
            FactDerivation(
                fact=current_fact,
                depth=fact_depth.get(fact_id, 0),
                confidence=fact_confidence.get(fact_id, 0.0),
                derived_by_rule=fact_derivation.get(fact_id, (None, []))[0],
                proven=True,
            )
        )

        derivation = fact_derivation.get(fact_id)
        if derivation is not None:
            _, premise_ids = derivation
            for premise_id in premise_ids:
                node.childrens.append(self._build_explanation_subtree(
                    premise_id,
                    fact_confidence=fact_confidence,
                    fact_depth=fact_depth,
                    fact_derivation=fact_derivation,
                    visiting=visiting,
                ))

        visiting.remove(fact_id)
        return node

    def forward_chain(self, facts_ids: Sequence[int], *, max_iterations: int = 10_000, min_confidence: float = 0.0) -> Tree[FactDerivation]:
        """
        Выполняет прямой вывод на основе текущих фактов и правил с учетом уверенности.

        :param facts_ids: Идентификаторы фактов для инициализации
        :type facts_ids: Sequence[int]
        :param max_iterations: Максимальное количество итераций для предотвращения бесконечных циклов
        :type max_iterations: int
        :param min_confidence: Минимальный порог уверенности для выведенного факта (0.0-1.0)
        :type min_confidence: float
        :return: Дерево объяснения вывода (итоговые факты -> их предпосылки)
        :rtype: Tree[FactDerivation]
        """
        fact_confidence: Dict[int, float] = {fid: 1.0 for fid in facts_ids}
        axioms: Set[int] = set(facts_ids)
        fact_depth: Dict[int, int] = {fid: 0 for fid in facts_ids}
        fact_derivation: Dict[int, tuple[int, List[int]]] = {}  # fact_id -> (rule_id, premise_ids)
        iterations = 0
        max_depth_reached = 0

        logging.info(f"Начало прямого вывода с {len(facts_ids)} начальными фактами")
        
        while iterations < max_iterations:
            new_fact_derived = False
            iteration_facts = []

            for rule_node in self.rules.values():
                rule = rule_node.value
                if all(premise_id in axioms for premise_id in rule.premise):
                    if rule.conclusion not in axioms:
                        conclusion_fact_node = self.facts.get(rule.conclusion)
                        if conclusion_fact_node:
                            premise_confidences = [
                                fact_confidence.get(pid, 1.0) for pid in rule.premise
                            ]
                            rule_confidence = rule.confidence if rule.confidence is not None else 1.0
                            
                            derived_confidence = min(premise_confidences + [rule_confidence])
                            
                            if derived_confidence >= min_confidence:
                                premise_depths = [fact_depth.get(pid, 0) for pid in rule.premise]
                                current_depth = max(premise_depths) + 1 if premise_depths else 1
                                
                                derived_fact_id = conclusion_fact_node.value.id
                                axioms.add(rule.conclusion)
                                fact_confidence[derived_fact_id] = derived_confidence
                                fact_depth[derived_fact_id] = current_depth
                                fact_derivation[derived_fact_id] = (rule.id, rule.premise)
                                new_fact_derived = True
                                max_depth_reached = max(max_depth_reached, current_depth)

                                iteration_facts.append((derived_fact_id, current_depth, rule.id))
                                
                                logging.info(
                                    f"[Глубина {current_depth}] Выведен факт #{derived_fact_id}: {conclusion_fact_node.value.value} "
                                    f"(уверенность={derived_confidence:.2f}, правило #{rule.id})"
                                )
                            else:
                                logging.debug(
                                    f"Факт {conclusion_fact_node.value.value} не выведен: "
                                    f"уверенность {derived_confidence:.2f} < порога {min_confidence:.2f}"
                                )

            if iteration_facts:
                logging.info(f"Итерация {iterations + 1}: выведено {len(iteration_facts)} новых фактов")
                
            if not new_fact_derived:
                break
            iterations += 1

        else:
            logging.warning("Достигнуто максимальное количество итераций при прямом выводе.")

        logging.info(f"Прямой вывод завершен. Максимальная глубина вывода: {max_depth_reached}")
        logging.info(f"Всего выведено фактов: {len(fact_derivation)}")
        
        # Выводим статистику по глубине
        depth_stats: Dict[int, int] = {}
        for fact_id, depth in fact_depth.items():
            if fact_id not in facts_ids:  # Не считаем начальные факты
                depth_stats[depth] = depth_stats.get(depth, 0) + 1
        
        if depth_stats:
            logging.info("Распределение фактов по глубине вывода:")
            for depth in sorted(depth_stats.keys()):
                logging.info(f"  Глубина {depth}: {depth_stats[depth]} фактов")

        # Собираем «финальные» выводы: те, которые не используются как предпосылка других выведенных фактов.
        derived_ids: Set[int] = set(fact_derivation.keys())
        used_as_premise: Set[int] = set()
        for _, premise_ids in fact_derivation.values():
            used_as_premise.update(premise_ids)

        final_ids = sorted(
            (derived_ids - used_as_premise) or derived_ids,
            key=lambda fid: (fact_depth.get(fid, 0), fact_confidence.get(fid, 0.0)),
            reverse=True,
        )

        root_fact = Fact(id=0, value="Дерево вывода", confidence=1.0)
        root = Node(FactDerivation(fact=root_fact, depth=0, confidence=1.0, derived_by_rule=None, proven=True))
        tree = Tree(root)

        visiting: Set[int] = set()
        for fid in final_ids:
            root.childrens.append(self._build_explanation_subtree(
                fid,
                fact_confidence=fact_confidence,
                fact_depth=fact_depth,
                fact_derivation=fact_derivation,
                visiting=visiting,
            ))

        return tree

    def backward_chain(
        self,
        facts_ids: Sequence[int],
        *,
        max_depth: int = 20,
        min_confidence: float = 0.0,
    ) -> Tree[FactDerivation]:
        """
        Выполняет обратный вывод с построением И/ИЛИ дерева.

        :param facts_ids: Идентификаторы целевых фактов
        :type facts_ids: Sequence[int]
        :param max_depth: Максимальная глубина поиска
        :type max_depth: int
        :param min_confidence: Минимальный порог уверенности
        :type min_confidence: float
        :return: Дерево объяснения вывода
        :rtype: Tree[FactDerivation]
        """
        logging.info(
            f"Начало обратного вывода. Целевых фактов: {len(facts_ids)}, "
            f"макс глубина: {max_depth}, порог уверенности: {min_confidence:.2f}"
        )
        
        stack: list[tuple[int, int, Optional[Node[FactDerivation]]]] = []
        root = Node(FactDerivation(fact=Fact(id=0, value="Дерево вывода", confidence=1.0), 
                        depth=0, confidence=1.0, derived_by_rule=None, proven=True))
        tree = Tree(root)
        
        for fid in facts_ids:
            stack.append((fid, 0, root))
        
        visited: Dict[int, tuple[Node[FactDerivation], int]] = {}  # fact_id -> (node, depth)
        
        while stack:
            fact_id, depth, parent_node = stack.pop()
            
            if depth > max_depth:
                logging.debug(
                    f"Пропуск факта #{fact_id}: глубина {depth} превышает предел {max_depth}"
                )
                continue
            
            if fact_id in visited:
                prev_node, prev_depth = visited[fact_id]
                if depth >= prev_depth:
                    logging.debug(
                        f"Пропуск факта #{fact_id}: уже посещён на меньшей глубине ({prev_depth})"
                    )
                    continue
            
            fact_node = self.facts.get(fact_id)
            if not fact_node:
                logging.debug(f"Неизвестный факт #{fact_id} — пропуск")
                continue
            
            fact_value = fact_node.value
            current_node = Node(
                FactDerivation(
                    fact=fact_value,
                    depth=depth,
                    confidence=fact_value.confidence if fact_value.confidence is not None else 1.0,
                    derived_by_rule=None,
                    proven=True,
                )
            )
            
            if parent_node:
                parent_node.childrens.append(current_node)
                logging.debug(
                    f"[Глубина {depth}] Добавлен факт #{fact_id}: {fact_value.value} "
                    f"(уверенность={current_node.value.confidence:.2f})"
                )
            
            visited[fact_id] = (current_node, depth)
            
            applicable_rules: list[tuple[Rule, float]] = []
            for rule_node in self.rules.values():
                rule = rule_node.value

                if rule.conclusion == fact_id:
                    rule_confidence = rule.confidence if rule.confidence is not None else 1.0
                    applicable_rules.append((rule, rule_confidence))
            if not applicable_rules:
                logging.debug(f"Правила, ведущие к факту #{fact_id}, не найдены")
            
            for rule, rule_conf in applicable_rules:
                if rule.premise and depth + 1 <= max_depth and rule_conf >= min_confidence:
                    rule_node_item = Node(
                        FactDerivation(
                            fact=Fact(id=-rule.id, value=f"Правило #{rule.id}", confidence=rule_conf),
                            depth=depth + 1,
                            confidence=rule_conf,
                            derived_by_rule=rule.id,
                            proven=True,
                        )
                    )
                    current_node.childrens.append(rule_node_item)
                    logging.info(
                        f"[Глубина {depth + 1}] Применено правило #{rule.id} → факт #{fact_id} "
                        f"(уверенность правила={rule_conf:.2f}, предпосылок={len(rule.premise)})"
                    )
                    
                    for premise_id in reversed(rule.premise):
                        stack.append((premise_id, depth + 2, rule_node_item))
                    logging.debug(
                        f"Поставлены в стек предпосылки для правила #{rule.id}: {rule.premise} "
                        f"(будут исследованы на глубине {depth + 2})"
                    )
                else:
                    logging.debug(
                        f"Пропуск правила #{rule.id}: условие не выполнено (premise={len(rule.premise)}, "
                        f"глубина={depth + 1} > {max_depth} или уверенность {rule_conf:.2f} < {min_confidence:.2f})"
                    )
        
        logging.info(
            f"Обратный вывод завершен. Посещено фактов: {len(visited)}, "
            f"макс. глубина дерева: {tree.max_depth()}"
        )
        return tree


def format_derivation_tree(tree: Tree[FactDerivation], *, max_depth: int = 4) -> str:
    lines: list[str] = []
    for node, depth in tree.iter_nodes_preorder():
        if depth > max_depth:
            continue
        item = node.value
        prefix = "  " * depth
        rule_part = f" (правило #{item.derived_by_rule})" if item.derived_by_rule is not None else ""
        status = "" if item.proven else " [НЕ ДОКАЗАНО]"
        conf_part = f" уверенность={item.confidence:.2f}" if item.fact.id != 0 else ""
        lines.append(f"{prefix}- #{item.fact.id}: {item.fact.value}{rule_part}{conf_part}{status}")
    return "\n".join(lines)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) >= 2 else 'forward'
    if mode not in {'forward', 'backward'}:
        print("Использование: python main.py [forward|backward]")
        return

    logging.info("Запуск экспертной системы")
    expert_system = ExpertSystem()
    expert_system.load_facts()
    expert_system.load_rules()
    
    print("\n=== Экспертная система рекомендаций игр ===")
    print(f"Загружено фактов: {len(expert_system.facts)}")
    print(f"Загружено правил: {len(expert_system.rules)}")
    print("\nВведите ID известных фактов через запятую:")
    
    fact_ids = list(input("> ").split(','))
    fact_ids = [int(fid.strip()) for fid in fact_ids if fid.strip().isdigit()]

    print(f"\nНачальные факты ({len(fact_ids)}):")
    for fid in fact_ids:
        fact_node = expert_system.facts.get(fid)
        if fact_node:
            print(f"  #{fid}: {fact_node.value.value}")
    
    
    print("\n" + "="*70)
    if mode == 'forward':
        tree = expert_system.forward_chain(fact_ids)
    else:
        tree = expert_system.backward_chain(fact_ids)
    print("="*70)
    

    print("\n=== Результаты вывода ===")
    # Собираем все выведенные факты из дерева (кроме корня и начальных фактов)
    derived_values: list[FactDerivation] = []
    for node, _ in tree.iter_nodes_preorder():
        item = node.value
        if item.fact.id in (0, *fact_ids):
            continue
        if item.proven:
            derived_values.append(item)

    # Убираем дубликаты по id (в дереве один факт может встречаться несколько раз)
    derived_by_id: Dict[int, FactDerivation] = {}
    for item in derived_values:
        existing = derived_by_id.get(item.fact.id)
        if existing is None or item.confidence > existing.confidence:
            derived_by_id[item.fact.id] = item
    derived = list(derived_by_id.values())

    print(f"Всего выведено новых фактов: {len(derived)}")

    print("\nДерево вывода:")
    print(format_derivation_tree(tree))


    recommendations = [d.fact for d in derived if d.fact.value.startswith("Рекомендация:")]
    genres = [d.fact for d in derived if "жанр" in d.fact.value]
    formats = [d.fact for d in derived if "формат" in d.fact.value]
    structures = [d.fact for d in derived if "структура" in d.fact.value]
    user_preferences = [d.fact for d in derived if "предпочитает" in d.fact.value]
    user_loves = [d.fact for d in derived if "любит" in d.fact.value]
    user_wants = [d.fact for d in derived if "хочет" in d.fact.value]
    
    if user_preferences:
        print(f"\nПредпочтения пользователя ({len(user_preferences)}):")
        for fact in sorted(user_preferences, key=lambda x: x.confidence if x.confidence is not None else 0, reverse=True):
            confidence = fact.confidence if fact.confidence is not None else 1.0
            print(f"  • {fact.value.replace('Пользователь предпочитает: ', '')} (уверенность: {confidence:.2f})")
    
    if user_loves:
        print(f"\nЧто пользователь любит ({len(user_loves)}):")
        for fact in sorted(user_loves, key=lambda x: x.confidence if x.confidence is not None else 0, reverse=True):
            confidence = fact.confidence if fact.confidence is not None else 1.0
            print(f"  • {fact.value.replace('Пользователь любит: ', '')} (уверенность: {confidence:.2f})")
    
    if user_wants:
        print(f"\nЧто пользователь хочет ({len(user_wants)}):")
        for fact in sorted(user_wants, key=lambda x: x.confidence if x.confidence is not None else 0, reverse=True):
            confidence = fact.confidence if fact.confidence is not None else 1.0
            print(f"  • {fact.value.replace('Пользователь хочет: ', '')} (уверенность: {confidence:.2f})")

    if genres:
        print(f"\nПодходящие жанры ({len(genres)}):")
        for fact in sorted(genres, key=lambda x: x.confidence if x.confidence is not None else 0, reverse=True):
            confidence = fact.confidence if fact.confidence is not None else 1.0
            print(f"  • {fact.value.replace('Подходит жанр: ', '')} (уверенность: {confidence:.2f})")
    
    if formats:
        print(f"\nПодходящие форматы ({len(formats)}):")
        for fact in sorted(formats, key=lambda x: x.confidence if x.confidence is not None else 0, reverse=True):
            confidence = fact.confidence if fact.confidence is not None else 1.0
            print(f"  • {fact.value.replace('Подходит формат: ', '')} (уверенность: {confidence:.2f})")
    
    if structures:
        print(f"\nПодходящие структуры ({len(structures)}):")
        for fact in sorted(structures, key=lambda x: x.confidence if x.confidence is not None else 0, reverse=True):
            confidence = fact.confidence if fact.confidence is not None else 1.0
            print(f"  • {fact.value.replace('Подходит структура: ', '')} (уверенность: {confidence:.2f})")
    
    if recommendations:
        print(f"\nРекомендуемые игры ({len(recommendations)}):")
        for fact in sorted(recommendations, key=lambda x: x.confidence if x.confidence is not None else 0, reverse=True)[:10]:
            confidence = fact.confidence if fact.confidence is not None else 1.0
            print(f"  • {fact.value.replace('Рекомендация: ', '')} (уверенность: {confidence:.2f})")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
