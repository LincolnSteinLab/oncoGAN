import re
import random
import pandas as pd

def norm_chr(chrom) -> str:

    """
    Helper function to standardize chromosome names
    """

    return str(chrom).replace('chr', '')

class Segment:
    def __init__(self, hap:str, chrom:str, start:int, end:int, label:str, mutations:dict|None=None, forward:bool=True):
        self.hap:str = hap
        self.chrom:str = chrom
        self.start:int = start # 0-based (SimChA coordinates)
        self.end:int = end # 0-based, not included
        self.label:str = label # Allele lineage: H1, H2 and one '_dup<event_id>' for each CNA event that copied it
        self.mutations:dict = mutations if mutations is not None else {} # Mutation ID -> 1-based position
        self.forward:bool = forward # False if the segment is inverted in its contig (start and end are always reference coordinates)

    @property
    def length(self) -> int:
        return self.end - self.start

    def contains(self, chrom:str, pos:int) -> bool:

        """
        Function to check if a given 1-based position (mutation) falls within this segment. The chromosome must be already standardized
        """

        return self.chrom == chrom and self.start < pos <= self.end

    def sub_segment(self, start_offset:int, end_offset:int, label:str) -> 'Segment':

        """
        Function to copy part of this segment, together with its mutations. Offsets follow the segment orientation in the contig
        """

        if self.forward:
            start:int = self.start + start_offset
            end:int = self.start + end_offset
        else:
            # Inverted segments are read from their reference end
            start:int = self.end - end_offset
            end:int = self.end - start_offset
        mutations:dict = {mut_id: pos for mut_id, pos in self.mutations.items() if start < pos <= end}
        return Segment(self.hap, self.chrom, start, end, label, mutations, self.forward)

    def inverted(self) -> 'Segment':

        """
        Function to get this segment in the opposite orientation (same alleles and mutations)
        """

        return Segment(self.hap, self.chrom, self.start, self.end, self.label, self.mutations, not self.forward)

    def region(self) -> str:

        """
        Region in SimChA format
        """

        return f"{self.hap}{'>' if self.forward else '<'}chr{self.chrom}[{self.start}:{self.end})"

class TumorGenome:
    def __init__(self, chrom_sizes_path:str, sex:str):

        """
        The genome is a list of contigs (as in SimChA), and each contig is a list of segments. Contig indexes are the ones used in SimChA event descriptions
        """

        self.contigs:list[list[Segment]] = []
        self.segments_by_chrom:dict|None = None

        chrom_sizes:list[tuple[str, int]] = []
        with open(chrom_sizes_path, 'r') as sizes:
            for line in sizes:
                # Skip the header and comments (lines starting with '#')
                if line.startswith('#') or not line.strip():
                    continue
                cols:list = line.strip().split('\t')
                chrom_sizes.append((norm_chr(cols[0]), int(cols[1])))

        # First all H1 chromosomes, then all H2 chromosomes. Males have X in H1 and Y in H2, females two copies of X and no Y
        for hap in ['H1', 'H2']:
            for chrom, length in chrom_sizes:
                if chrom == 'X' and hap == 'H2' and sex == 'M':
                    continue
                if chrom == 'Y' and not (hap == 'H2' and sex == 'M'):
                    continue
                self.contigs.append([Segment(hap, chrom, 0, length, label=hap)])

    @staticmethod
    def contig_length(contig:list[Segment]) -> int:
        return sum(seg.length for seg in contig)

    @staticmethod
    def copy_range(contig:list[Segment], start:int, end:int, label_suffix:str='') -> list[Segment]:

        """
        Function to copy the [start, end) range of a contig (contig coordinates). The suffix is added to the label of the new copies
        """

        segments:list[Segment] = []
        offset:int = 0
        for seg in contig:
            seg_start:int = max(start, offset)
            seg_end:int = min(end, offset + seg.length)
            if seg_start < seg_end:
                segments.append(seg.sub_segment(seg_start - offset, seg_end - offset, seg.label + label_suffix))
            offset += seg.length
        return segments

    @staticmethod
    def invert_contig(contig:list[Segment]) -> list[Segment]:

        """
        Function to invert a contig (or part of it): the order of the segments and their orientation are reversed
        """

        return [seg.inverted() for seg in reversed(contig)]

    def apply_cna(self, row:pd.Series):

        """
        Function to apply a SimChA copy number event to the genome. The mutations in the affected segments are copied or removed with them
        """

        event_type:str = row['event_type']
        dup_suffix:str = f"_dup{row['event_id']}"
        description:dict = dict(item.split(':') for item in str(row['description']).split(';') if ':' in item)

        # Events that don't change the karyotype
        if event_type in ['Pass', 'Skip']:
            return

        # Whole genome doubling copies every contig (also the empty ones, to keep SimChA indexes)
        if event_type == 'WholeGenomeDoubling':
            self.contigs += [self.copy_range(contig, 0, self.contig_length(contig), dup_suffix) for contig in self.contigs]
            self.segments_by_chrom = None
            return

        # Translocation: contigA:<index>;contigB:<index>;posA:<pos>;posB:<pos>;invertedB:<True|False>
        if event_type == 'Translocation':
            contig_a:list[Segment] = self.contigs[int(description['contigA'])]
            contig_b:list[Segment] = self.contigs[int(description['contigB'])]
            # Contig B is inverted before the exchange if the junction is inverted
            if description['invertedB'] == 'True':
                contig_b = self.invert_contig(contig_b)
            pos_a:int = int(description['posA'])
            pos_b:int = int(description['posB'])
            length_a:int = self.contig_length(contig_a)
            length_b:int = self.contig_length(contig_b)
            # Reciprocal exchange of the contig ends
            self.contigs[int(description['contigA'])] = self.copy_range(contig_a, 0, pos_a) + self.copy_range(contig_b, pos_b, length_b)
            self.contigs[int(description['contigB'])] = self.copy_range(contig_b, 0, pos_b) + self.copy_range(contig_a, pos_a, length_a)
            self.segments_by_chrom = None
            return

        # The rest of events affect a single contig: contig:<index>;length:<length>;start:<start>;end:<end>
        contig_id:int = int(description['contig'])
        contig:list[Segment] = self.contigs[contig_id]
        length:int = self.contig_length(contig)
        start:int = int(description.get('start', 0))
        end:int = int(description.get('end', length))

        if event_type == 'ChromDeletion':
            self.contigs[contig_id] = []
        elif event_type in ['TailDeletion', 'ArmDeletion', 'InternalDeletion', 'CentromereBoundDeletion']:
            self.contigs[contig_id] = self.copy_range(contig, 0, start) + self.copy_range(contig, end, length)
        elif event_type == 'ChromDuplication':
            self.contigs.append(self.copy_range(contig, 0, length, dup_suffix))
        elif event_type in ['TailDuplication', 'ArmDuplication']:
            self.contigs.append(self.copy_range(contig, start, end, dup_suffix))
        elif event_type in ['InternalDuplication', 'CentromereBoundDuplication']:
            # Tandem duplication: the second copy of the [start, end) range is the new one
            self.contigs[contig_id] = self.copy_range(contig, 0, end) + self.copy_range(contig, start, end, dup_suffix) + self.copy_range(contig, end, length)
        elif event_type == 'InvertedDuplication':
            # Same as the tandem duplication, but the new copy is inverted
            self.contigs[contig_id] = self.copy_range(contig, 0, end) + self.invert_contig(self.copy_range(contig, start, end, dup_suffix)) + self.copy_range(contig, end, length)
        elif event_type == 'InternalInversion':
            self.contigs[contig_id] = self.copy_range(contig, 0, start) + self.invert_contig(self.copy_range(contig, start, end)) + self.copy_range(contig, end, length)
        else:
            raise ValueError(f"CNA event '{event_type}' is not supported when annotating mutations")

        self.segments_by_chrom = None

    def chrom_segments(self, chrom:str) -> list[Segment]:

        """
        Function to get all the segments of a chromosome
        """

        if self.segments_by_chrom is None:
            self.segments_by_chrom = {}
            for contig in self.contigs:
                for seg in contig:
                    self.segments_by_chrom.setdefault(seg.chrom, []).append(seg)
        return self.segments_by_chrom.get(chrom, [])

    def assign_mutation(self, mut_id:int, chrom:str, pos:int):

        """
        Function to assign a mutation to one of the alleles present at that position
        """

        chrom = norm_chr(chrom)
        candidates:list[Segment] = [seg for seg in self.chrom_segments(chrom) if seg.contains(chrom, pos)]
        if candidates:
            random.choice(candidates).mutations[mut_id] = pos

    def annotate_mutation(self, mut_id:int, chrom:str, pos:int) -> tuple[int, list[str]]:

        """
        Function to get the total number of alleles at the mutation position and the alleles carrying the mutation
        """

        chrom = norm_chr(chrom)
        cn_total:int = 0
        alleles:list[str] = []
        for seg in self.chrom_segments(chrom):
            if seg.contains(chrom, pos):
                cn_total += 1
                if mut_id in seg.mutations:
                    alleles.append(seg.label)
        # Sort the alleles by lineage (H1, H1_dup2, H1_dup2_dup10, H1_dup10, H2...)
        alleles = sorted(alleles, key=lambda label: [int(n) for n in re.findall(r'\d+', label)])
        return (cn_total, alleles)
